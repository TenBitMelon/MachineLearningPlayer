package com.tenbitmelon.machinelearningplayer.environment;

import com.tenbitmelon.machinelearningplayer.models.LoggedStatistics;

import javax.annotation.Nullable;

public record StepResult(
    Observation observation,
    ServerObservation serverObservation,
    float reward,
    boolean terminated,
    boolean truncated,
    float myHealth,
    float targetHealth,
    LoggedStatistics stats,
    @Nullable Outcome outcome
) {
    public int logicalOrTerminationAndTruncation() {
        return (terminated || truncated) ? 1 : 0;
    }

    public enum Outcome {
        WIN, LOSS, DRAW
    }
}
