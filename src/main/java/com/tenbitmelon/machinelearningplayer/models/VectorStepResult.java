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
                               @Nullable Tensor nextValuePreReset, StepResult.Outcome[] outcomes) {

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

    public int[] logicalOrTerminationsAndTruncations() {
        // stepResult.terminated() || stepResult.truncated();
        int[] ors = new int[terminated.length];
        for (int i = 0; i < terminated.length; i++) {
            ors[i] = terminated[i] || truncated[i] ? 1 : 0;
        }
        return ors;
    }

    public Tensor observationsTensor() {
        return VectorStepResult.createObservationTensor(observations);
    }

    public Tensor serverObservationsTensor() {
        return VectorStepResult.createServerObservationTensor(serverObservations);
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

    public int[] terminatedInt() {
        int[] terminatedInt = new int[terminated.length];
        for (int i = 0; i < terminated.length; i++) {
            terminatedInt[i] = terminated[i] ? 1 : 0;
        }
        return terminatedInt;
    }

    public int[] truncatedInt() {
        int[] truncatedInt = new int[truncated.length];
        for (int i = 0; i < truncated.length; i++) {
            truncatedInt[i] = truncated[i] ? 1 : 0;
        }
        return truncatedInt;
    }
}
