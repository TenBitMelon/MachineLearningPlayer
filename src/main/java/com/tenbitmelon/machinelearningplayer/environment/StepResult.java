package com.tenbitmelon.machinelearningplayer.environment;

import com.tenbitmelon.machinelearningplayer.debugger.ui.controls.LoggedStatistics;

public record StepResult(
    Observation observation,
    float reward,
    boolean terminated,
    boolean truncated,
    float myHealth,
    float targetHealth,
    LoggedStatistics stats
) implements AutoCloseable {
    public int logicalOrTerminationAndTruncation() {
        return (terminated || truncated) ? 1 : 0;
    }

    @Override
    public void close() {
        observation.close();
    }
}
