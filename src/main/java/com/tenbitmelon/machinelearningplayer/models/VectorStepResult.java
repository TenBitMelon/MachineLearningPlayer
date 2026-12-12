package com.tenbitmelon.machinelearningplayer.models;

import com.tenbitmelon.machinelearningplayer.debugger.ui.controls.LoggedStatistics;
import com.tenbitmelon.machinelearningplayer.environment.Observation;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;

import javax.annotation.Nullable;

public record VectorStepResult(Observation[] observations, float[] rewards, boolean[] terminated,
                               boolean[] truncated, LoggedStatistics stats,
                               @Nullable Tensor nextValuePreReset) implements AutoCloseable {
    static Tensor createObservationTensor(Observation[] observations) {
        TensorVector tensorVector = new TensorVector();
        for (Observation observation : observations) {
            Tensor tensor = observation.tensor();
            tensorVector.push_back(tensor);
        }
        Tensor stack = torch.stack(tensorVector, 0);  // (OBSERVATION_SPACE_SIZE,) x N -> (N, OBSERVATION_SPACE_SIZE)
        tensorVector.close();
        return stack;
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
        return createObservationTensor(observations);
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

    @Override
    public void close() {
        for (Observation observation : observations) {
            observation.close();
        }
    }
}
