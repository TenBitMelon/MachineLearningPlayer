package com.tenbitmelon.machinelearningplayer.models;

import com.tenbitmelon.machinelearningplayer.ExperimentConfig;
import com.tenbitmelon.machinelearningplayer.debugger.ui.controls.LoggedStatistics;
import com.tenbitmelon.machinelearningplayer.environment.Action;
import com.tenbitmelon.machinelearningplayer.environment.MinecraftEnvironment;
import com.tenbitmelon.machinelearningplayer.environment.Observation;
import com.tenbitmelon.machinelearningplayer.environment.StepResult;
import org.bytedeco.pytorch.Device;
import org.bytedeco.pytorch.NoGradGuard;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;

import java.util.Arrays;
import java.util.concurrent.ThreadLocalRandom;
import java.util.stream.IntStream;

import static com.tenbitmelon.machinelearningplayer.models.TrainingManager.zerosLikeNumEnvs;
import static com.tenbitmelon.machinelearningplayer.models.VectorStepResult.createObservationTensor;
import static com.tenbitmelon.machinelearningplayer.util.Utils.tensorString;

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
            environments[i] = new MinecraftEnvironment(args);
            if (i % 2 == 1) {
                environments[i].setTarget(environments[i - 1].agent);
                environments[i - 1].setTarget(environments[i].agent);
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

        for (int i = 0; i < numEnvs; i += 2) {
            int initialStep = firstReset
                ? ThreadLocalRandom.current().nextInt(Math.max(1, args.maxEnvironmentSteps))
                : 0;
            environments[i].reset(initialStep);
            environments[i + 1].reset(initialStep);
        }
        firstReset = false;
        for (int i = 0; i < numEnvs; i++) {
            observations[i] = environments[i].getObservation();
        }

        return new VectorResetResult(observations);
    }

    public void preTickStep(float[] action) {
        for (int i = 0; i < numEnvs; i++) {
            environments[i].preTickStep(new Action(action, i));
        }
    }

    public VectorStepResult postTickStep(MinecraftRL model, MinecraftRL.LSTMState nextLstmState, Device device) {
        // LOGGER.debug("Post tick stepping in SyncedVectorEnvironment");
        Observation[] observations = new Observation[numEnvs];
        float[] rewards = new float[numEnvs];

        boolean[] terminated = new boolean[numEnvs];
        boolean[] truncated = new boolean[numEnvs];
        boolean anyTruncated = false;

        LoggedStatistics stats = new LoggedStatistics();

        for (int i = 0; i < numEnvs; i += 2) {

            StepResult stepResult = environments[i].postTickStep();
            rewards[i] = stepResult.reward();
            terminated[i] = stepResult.terminated();
            truncated[i] = stepResult.truncated();
            stats.add(stepResult.stats());

            StepResult oppositeStepResult = environments[i + 1].postTickStep();
            rewards[i + 1] = oppositeStepResult.reward();
            terminated[i + 1] = oppositeStepResult.terminated();
            truncated[i + 1] = oppositeStepResult.truncated();
            stats.add(oppositeStepResult.stats());

            assert terminated[i] == terminated[i + 1] : "Terminated flags do not match for opposite environments";
            assert truncated[i] == truncated[i + 1] : "Truncated flags do not match for opposite environments";
            anyTruncated |= truncated[i];

            observations[i] = stepResult.observation();
            observations[i + 1] = oppositeStepResult.observation();
        }
        
        Tensor nextValuePreReset = null;
        if (anyTruncated) {

            long[] pickedIndices = IntStream.range(0, numEnvs)
                .filter(i -> truncated[i])
                .asLongStream()
                .toArray();

            Observation[] picked = Arrays.stream(pickedIndices)
                .mapToObj(i -> observations[(int) i])
                .toArray(Observation[]::new);

            if (picked.length > 0) {
                NoGradGuard noGrad = new NoGradGuard();
                Tensor indices = torch.tensor(pickedIndices)
                    .to(device, torch.ScalarType.Long);

                Tensor observationTensor = VectorStepResult.createObservationTensor(picked).to(device, torch.ScalarType.Float);
                MinecraftRL.LSTMState pickedLSTMState = nextLstmState.reshapeForPickedEnvs(truncated);
                Tensor zerosLikePicked = zerosLikeNumEnvs.narrow(0, 0, picked.length);

                Tensor nextValuePreResetA = model.getValue(observationTensor, pickedLSTMState, zerosLikePicked);
                nextValuePreReset = zerosLikeNumEnvs.index_copy(0, indices, nextValuePreResetA.reshape(-1)); // (numEnvs,1) -> (numEnvs,)
                nextValuePreResetA.close();

                noGrad.close();
            }
        }


        for (int i = 0; i < numEnvs; i += 2) {
            if (terminated[i] || truncated[i]) {
                environments[i].reset();
                environments[i + 1].reset();
                observations[i] = environments[i].getObservation();
                observations[i + 1] = environments[i + 1].getObservation();
            }
        }

        return new VectorStepResult(
            observations,
            rewards,
            terminated,
            truncated,
            stats,
            nextValuePreReset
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
