package com.tenbitmelon.machinelearningplayer.environment;

import com.tenbitmelon.machinelearningplayer.ExperimentConfig;
import com.tenbitmelon.machinelearningplayer.models.LoggedStatistics;
import com.tenbitmelon.machinelearningplayer.models.MinecraftRL;
import com.tenbitmelon.machinelearningplayer.models.VectorResetResult;
import com.tenbitmelon.machinelearningplayer.models.VectorStepResult;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.NoGradGuard;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;

import java.util.Arrays;
import java.util.concurrent.ThreadLocalRandom;
import java.util.stream.IntStream;

import static com.tenbitmelon.machinelearningplayer.models.TrainingManager.zerosLikeNumEnvs;

public class SyncedVectorEnvironment {

    private final ExperimentConfig args;
    private final int numEnvs;
    private final MinecraftEnvironment[] environments;
    private boolean firstReset = true;

    public SyncedVectorEnvironment(ExperimentConfig args) {
        this.args = args;
        this.numEnvs = args.numEnvs;

        if (this.numEnvs % 2 != 0) {
            throw new IllegalArgumentException("numEnvs must be even for SyncedVectorEnvironment");
        }

        this.environments = new MinecraftEnvironment[numEnvs];
        for (int i = 0; i < numEnvs; i++) {
            environments[i] = new MinecraftEnvironment(args, i % 2 == 0 ? null : environments[i - 1]);
            if (i % 2 == 1) {
                environments[i].setTarget(environments[i - 1]);
                environments[i - 1].setTarget(environments[i]);
            }
        }
    }

    public Observation[] getObservation() {
        return Arrays.stream(environments)
            .map(MinecraftEnvironment::getObservation)
            .toArray(Observation[]::new);
    }

    public VectorResetResult reset() {
        Observation[] observations = new Observation[numEnvs];
        ServerObservation[] serverObservations = new ServerObservation[numEnvs];

        for (int i = 0; i < numEnvs; i += 2) {
            int initialStep = firstReset
                ? ThreadLocalRandom.current().nextInt(Math.max(1, args.maxEnvironmentSteps))
                : 0;
            environments[i].resetPair(environments[i + 1], initialStep);
        }
        firstReset = false;
        for (int i = 0; i < numEnvs; i++) {
            observations[i] = environments[i].getObservation();
            serverObservations[i] = environments[i].getServerObservation();
        }

        return new VectorResetResult(observations, serverObservations);
    }

    public void preTickStep(float[] action) {
        for (int i = 0; i < numEnvs; i++) {
            environments[i].preTickStep(new Action(action, i));
        }
    }

    public VectorStepResult postTickStep(MinecraftRL model, MinecraftRL.LSTMState nextLstmState, Device device, int[] learnerMask) {
        Observation[] observations = new Observation[numEnvs];
        ServerObservation[] serverObservations = new ServerObservation[numEnvs];
        float[] rewards = new float[numEnvs];

        boolean[] terminated = new boolean[numEnvs];
        boolean[] truncated = new boolean[numEnvs];
        boolean anyTruncated = false;

        LoggedStatistics stats = new LoggedStatistics();
        StepResult.Outcome[] outcomes = new StepResult.Outcome[numEnvs];

        for (int i = 0; i < numEnvs; i += 2) {
            StepResult stepResult = environments[i].postTickStep();
            rewards[i] = stepResult.reward();
            terminated[i] = stepResult.terminated();
            truncated[i] = stepResult.truncated();
            if (learnerMask[i] != 0) stats.add(stepResult.stats());
            outcomes[i] = stepResult.outcome();

            StepResult oppositeStepResult = environments[i + 1].postTickStep();
            rewards[i + 1] = oppositeStepResult.reward();
            terminated[i + 1] = oppositeStepResult.terminated();
            truncated[i + 1] = oppositeStepResult.truncated();
            if (learnerMask[i + 1] != 0) stats.add(oppositeStepResult.stats());

            assert terminated[i] == terminated[i + 1] : "Terminated flags do not match for opposite environments";
            assert truncated[i] == truncated[i + 1] : "Truncated flags do not match for opposite environments";
            anyTruncated |= truncated[i];

            observations[i] = stepResult.observation();
            observations[i + 1] = oppositeStepResult.observation();
            serverObservations[i] = stepResult.serverObservation();
            serverObservations[i + 1] = oppositeStepResult.serverObservation();
        }

        Tensor nextValuePreReset = null;
        if (anyTruncated) {

            long[] pickedIndices = IntStream.range(0, numEnvs)
                .filter(i -> truncated[i])
                .asLongStream()
                .toArray();

            Observation[] pickedObservations = Arrays.stream(pickedIndices)
                .mapToObj(i -> observations[(int) i])
                .toArray(Observation[]::new);

            ServerObservation[] pickedServerObservations = Arrays.stream(pickedIndices)
                .mapToObj(i -> serverObservations[(int) i])
                .toArray(ServerObservation[]::new);

            if (pickedObservations.length > 0) {
                NoGradGuard noGrad = new NoGradGuard();
                Tensor indices = torch.tensor(pickedIndices)
                    .to(device, torch.ScalarType.Long);

                Tensor observationTensor = VectorStepResult.createObservationTensor(pickedObservations).to(device, torch.ScalarType.Float);
                Tensor serverObservationTensor = VectorStepResult.createServerObservationTensor(pickedServerObservations).to(device, torch.ScalarType.Float);
                MinecraftRL.LSTMState pickedLSTMState = nextLstmState.reshapeForPickedEnvs(truncated);
                Tensor zerosLikePicked = zerosLikeNumEnvs.narrow(0, 0, pickedObservations.length);

                Tensor nextValuePreResetA = model.getValue(observationTensor, serverObservationTensor, pickedLSTMState, zerosLikePicked);
                nextValuePreReset = zerosLikeNumEnvs.index_copy(0, indices, nextValuePreResetA.reshape(-1)); // (numEnvs,1) -> (numEnvs,)
                nextValuePreResetA.close();

                noGrad.close();
            }
        }


        for (int i = 0; i < numEnvs; i += 2) {
            if (terminated[i] || truncated[i]) {
                environments[i].resetPair(environments[i + 1], 0);
                observations[i] = environments[i].getObservation();
                observations[i + 1] = environments[i + 1].getObservation();
                serverObservations[i] = environments[i].getServerObservation();
                serverObservations[i + 1] = environments[i + 1].getServerObservation();
            }
        }

        return new VectorStepResult(
            observations,
            serverObservations,
            rewards,
            terminated,
            truncated,
            stats,
            nextValuePreReset,
            outcomes
        );
    }

    public boolean isReady() {
        return Arrays.stream(environments)
            .allMatch(MinecraftEnvironment::isReady);
    }

    public MinecraftEnvironment getEnvironment(int index) {
        return environments[index];
    }
}
