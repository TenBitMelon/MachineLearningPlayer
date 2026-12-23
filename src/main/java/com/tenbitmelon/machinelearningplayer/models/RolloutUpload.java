package com.tenbitmelon.machinelearningplayer.models;

import com.tenbitmelon.machinelearningplayer.ExperimentConfig;
import org.bytedeco.cuda.cudart.CUevent_st;
import org.bytedeco.javacpp.FloatPointer;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.cuda.CUDAStream;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch_cuda;

import java.util.Arrays;

import static com.tenbitmelon.machinelearningplayer.environment.Observation.OBSERVATION_SPACE_SIZE;
import static com.tenbitmelon.machinelearningplayer.environment.ServerObservation.SERVER_OBSERVATION_SPACE_SIZE;
import static org.bytedeco.cuda.global.cudart.*;

final class RolloutUpload implements AutoCloseable {
    final Tensor observations;
    final Tensor serverObservations;
    final Tensor terminated;
    final Tensor truncated;
    final Tensor done;
    final Tensor rewards;
    ;
    private final int flags;
    private final int baseSize;
    private final float[] packed;
    private final Tensor host;
    private final Tensor gpu;
    private final Tensor hostBase;
    private final Tensor gpuBase;
    private final FloatPointer destination;
    private final CUevent_st copied = new CUevent_st();
    private final ExperimentConfig args;
    private boolean pending;
    private int count;

    RolloutUpload(ExperimentConfig args, Device device) {
        this.args = args;
        cudaEventCreateWithFlags(copied, cudaEventDisableTiming);

        flags = args.numEnvs * (OBSERVATION_SPACE_SIZE + SERVER_OBSERVATION_SPACE_SIZE);
        baseSize = flags + 4 * args.numEnvs;

        packed = new float[baseSize + args.numEnvs * (1 + OBSERVATION_SPACE_SIZE + SERVER_OBSERVATION_SPACE_SIZE)];
        try (BoolOptional pin = new BoolOptional(true);
             TensorOptions cpu = new TensorOptions(torch.ScalarType.Float);
             TensorOptions pinned = cpu.pinned_memory(pin);
             TensorOptions cuda = new TensorOptions(device)) {
            host = torch.zeros(new long[]{packed.length}, pinned);
            gpu = torch.zeros(new long[]{packed.length}, cuda);
        }

        assert host.is_pinned() : "Rollout staging requires page-locked host memory";

        destination = host.data_ptr_float();
        hostBase = host.narrow(0, 0, baseSize);
        gpuBase = gpu.narrow(0, 0, baseSize);
        observations = rows(0, args.numEnvs, OBSERVATION_SPACE_SIZE);
        serverObservations = rows(args.numEnvs * OBSERVATION_SPACE_SIZE, args.numEnvs, SERVER_OBSERVATION_SPACE_SIZE);
        terminated = gpu.narrow(0, flags, args.numEnvs);
        truncated = gpu.narrow(0, flags + args.numEnvs, args.numEnvs);
        done = gpu.narrow(0, flags + 2L * args.numEnvs, args.numEnvs);
        rewards = gpu.narrow(0, flags + 3L * args.numEnvs, args.numEnvs);
    }

    private Tensor rows(int offset, int length, int width) {
        try (Tensor flat = gpu.narrow(0, offset, length * width)) {
            return flat.view(length, width);
        }
    }

    void reset(VectorResetResult result) {
        for (int i = 0; i < args.numEnvs; i++) {
            putRow(i, result.observations()[i].data(), result.serverObservations()[i].data());
        }

        Arrays.fill(packed, flags, baseSize, 0f);
        count = 0;

        submit();
    }

    private void putRow(int i, float[] obs, float[] server) {
        System.arraycopy(obs, 0, packed, i * OBSERVATION_SPACE_SIZE, OBSERVATION_SPACE_SIZE);
        System.arraycopy(server, 0, packed, args.numEnvs * OBSERVATION_SPACE_SIZE + i * SERVER_OBSERVATION_SPACE_SIZE, SERVER_OBSERVATION_SPACE_SIZE);
    }

    void step(VectorStepResult result) {
        count = result.numTruncations();

        int row = 0;
        for (int i = 0; i < args.numEnvs; i++) {
            putRow(i, result.observations()[i].data(), result.serverObservations()[i].data());
            boolean term = result.terminated()[i];
            boolean trunc = result.truncated()[i];

            packed[flags + i] = term ? 1 : 0;
            packed[flags + args.numEnvs + i] = trunc ? 1 : 0;
            packed[flags + 2 * args.numEnvs + i] = term || trunc ? 1 : 0;

            if (trunc) {
                var prior = result.beforeReset();
                packed[baseSize + row] = i;

                assert prior != null;
                System.arraycopy(prior.observations()[i].data(), 0, packed, baseSize + count + row * OBSERVATION_SPACE_SIZE, OBSERVATION_SPACE_SIZE);
                System.arraycopy(prior.serverObservations()[i].data(), 0, packed,
                    baseSize + count * (1 + OBSERVATION_SPACE_SIZE) + row * SERVER_OBSERVATION_SPACE_SIZE, SERVER_OBSERVATION_SPACE_SIZE);

                row++;
            }
        }

        System.arraycopy(result.rewards(), 0, packed, flags + 3 * args.numEnvs, args.numEnvs);

        submit();
    }

    private void submit() {
        int length = baseSize + count * (1 + OBSERVATION_SPACE_SIZE + SERVER_OBSERVATION_SPACE_SIZE);

        // Waiting for previous read
        if (pending) cudaEventSynchronize(copied);

        destination.put(packed, 0, length);

        if (count == 0) {
            gpuBase.copy_(hostBase, true);
        } else {
            try (Tensor src = host.narrow(0, 0, length); Tensor dst = gpu.narrow(0, 0, length)) {
                dst.copy_(src, true);
            }
        }

        try (CUDAStream stream = torch_cuda.getCurrentCUDAStream()) {
            cudaEventRecord(copied, stream.stream());
        }
        pending = true;
    }

    Tensor bootstrap(MinecraftRL model, MinecraftRL.LSTMState state, Tensor zeros) {
        if (count == 0) return null;

        try (NoGradGuard guard = new NoGradGuard();
             Tensor slots = gpu.narrow(0, baseSize, count);
             Tensor indices = slots.to(torch.ScalarType.Long);

             Tensor obs = rows(baseSize + count, count, OBSERVATION_SPACE_SIZE);
             Tensor server = rows(baseSize + count * (1 + OBSERVATION_SPACE_SIZE), count, SERVER_OBSERVATION_SPACE_SIZE);
             Tensor hidden = state.hiddenState().index_select(1, indices);
             Tensor cell = state.cellState().index_select(1, indices);

             var selected = new MinecraftRL.LSTMState(hidden, cell);

             Tensor values = model.getValue(obs, server, selected, null);
             Tensor flat = values.reshape(-1)) {

            return zeros.index_copy(0, indices, flat);
        }
    }

    @Override
    public void close() {
        if (pending) cudaEventSynchronize(copied);
        cudaEventDestroy(copied);
        observations.close();
        serverObservations.close();
        terminated.close();
        truncated.close();
        done.close();
        rewards.close();
        gpuBase.close();
        hostBase.close();
        destination.close();
        gpu.close();
        host.close();
    }
}
