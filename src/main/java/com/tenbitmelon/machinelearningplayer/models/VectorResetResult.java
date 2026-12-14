package com.tenbitmelon.machinelearningplayer.models;

import com.tenbitmelon.machinelearningplayer.environment.Observation;
import org.bytedeco.pytorch.Tensor;

public record VectorResetResult(Observation[] observations) {
    public Tensor observationsTensor() {
        return VectorStepResult.createObservationTensor(observations);
    }

}
