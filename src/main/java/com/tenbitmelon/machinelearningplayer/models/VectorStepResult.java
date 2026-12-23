package com.tenbitmelon.machinelearningplayer.models;

import com.tenbitmelon.machinelearningplayer.environment.Observation;
import com.tenbitmelon.machinelearningplayer.environment.ServerObservation;
import com.tenbitmelon.machinelearningplayer.environment.StepResult;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.global.torch;

import javax.annotation.Nullable;

public record VectorStepResult(Observation[] observations, ServerObservation[] serverObservations, float[] rewards,
                               boolean[] terminated,
                               boolean[] truncated, LoggedStatistics stats,
                               @Nullable VectorResetResult beforeReset, StepResult.Outcome[] outcomes) {

    public static Tensor createObservationTensor(Observation[] observations) {
        float[] obsData = new float[observations.length * Observation.OBSERVATION_SPACE_SIZE];
        for (int i = 0; i < observations.length; i++) {
            System.arraycopy(observations[i].data(), 0, obsData, i * Observation.OBSERVATION_SPACE_SIZE, Observation.OBSERVATION_SPACE_SIZE);
        }

        Tensor tensor = torch.tensor(obsData);
        Tensor reshape = tensor.reshape(observations.length, Observation.OBSERVATION_SPACE_SIZE);
        tensor.close();
        return reshape;
    }

    public static Tensor createServerObservationTensor(ServerObservation[] serverObservations) {
        float[] obsData = new float[serverObservations.length * ServerObservation.SERVER_OBSERVATION_SPACE_SIZE];
        for (int i = 0; i < serverObservations.length; i++) {
            System.arraycopy(serverObservations[i].data(), 0, obsData, i * ServerObservation.SERVER_OBSERVATION_SPACE_SIZE, ServerObservation.SERVER_OBSERVATION_SPACE_SIZE);
        }

        Tensor tensor = torch.tensor(obsData);
        Tensor reshape = tensor.reshape(serverObservations.length, ServerObservation.SERVER_OBSERVATION_SPACE_SIZE);
        tensor.close();
        return reshape;
    }

    public int numTruncations() {
        int count = 0;
        for (boolean truncated : truncated) {
            if (truncated) {
                count++;
            }
        }
        return count;
    }

    public int numTerminations() {
        int count = 0;
        for (boolean terminated : terminated) {
            if (terminated) {
                count++;
            }
        }
        return count;
    }
}
