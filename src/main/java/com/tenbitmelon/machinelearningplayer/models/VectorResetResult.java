package com.tenbitmelon.machinelearningplayer.models;

import com.tenbitmelon.machinelearningplayer.environment.Observation;
import com.tenbitmelon.machinelearningplayer.environment.ServerObservation;
import org.bytedeco.pytorch.Tensor;

public record VectorResetResult(Observation[] observations, ServerObservation[] serverObservations) {
    public Tensor observationsTensor() {
        return VectorStepResult.createObservationTensor(observations);
    }

    public Tensor serverObservationsTensor() {
        return VectorStepResult.createServerObservationTensor(serverObservations);
    }

}
