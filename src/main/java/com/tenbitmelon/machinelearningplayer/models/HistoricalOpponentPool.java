package com.tenbitmelon.machinelearningplayer.models;

import com.tenbitmelon.machinelearningplayer.ExperimentConfig;
import org.bytedeco.javacpp.PointerScope;
import org.bytedeco.pytorch.*;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.*;

public final class HistoricalOpponentPool implements AutoCloseable {
    private final ExperimentConfig args;
    private final Device device;
    private final Path directory;
    private final List<Path> archive = new ArrayList<>();
    private final MinecraftRL[] opponents;

    private final double probability;
    private final Random random;
    private final int[] opponentSlots;

    public HistoricalOpponentPool(ExperimentConfig args, Device device) {
        this(args, device, Path.of("training", args.experimentId, "opponent_snapshots"));
    }

    HistoricalOpponentPool(ExperimentConfig args, Device device, Path directory) {
        this.args = args;
        this.device = device;
        this.directory = directory;

        if (args.numEnvs <= 0 || args.numEnvs % 2 != 0 || !Double.isFinite(args.historicalOpponentProbability)
            || args.historicalOpponentProbability < 0 || args.historicalOpponentProbability > 1) {
            throw new IllegalArgumentException("Expected even positive numEnvs and a probability in [0, 1]");
        }

        this.probability = args.historicalOpponentProbability;
        this.random = new Random();
        opponentSlots = new int[args.numEnvs / 2];
        Arrays.fill(opponentSlots, -1);

        opponents = new MinecraftRL[args.numEnvs / 2];
        if (args.historicalOpponentProbability > 0) {
            for (int pair = 0; pair < opponents.length; pair++) {
                opponents[pair] = new MinecraftRL(args, device, false);
                opponents[pair].eval();
            }
        }

        if (args.startingCheckpoint != null && Files.isDirectory(directory)) {
            try (var paths = Files.list(directory)) {
                paths.filter(p -> p.getFileName().toString().matches("[0-9]+\\.pt"))
                    .filter(p -> snapshotIteration(p) < args.startingCheckpoint)
                    .sorted(Comparator.comparingLong(HistoricalOpponentPool::snapshotIteration))
                    .forEach(archive::add);
            } catch (IOException e) {
                throw new IllegalStateException("Cannot read opponent snapshot archive", e);
            }
        }
    }

    private static long snapshotIteration(Path path) {
        String name = path.getFileName().toString();
        return Long.parseLong(name.substring(0, name.length() - 3));
    }

    public void capture(MinecraftRL learner, int completedIteration) {
        if (args.historicalOpponentProbability == 0 || completedIteration % args.snapshotInterval != 0) return;

        Path target = directory.resolve(completedIteration + ".pt");
        Path temporary = directory.resolve(completedIteration + ".pt.tmp");

        try {
            Files.createDirectories(directory);

            try (OutputArchive output = new OutputArchive()) {
                learner.save(output);
                output.save_to(temporary.toString());
            }

            Files.move(temporary, target, StandardCopyOption.ATOMIC_MOVE);
            archive.add(target);
        } catch (IOException e) {
            throw new IllegalStateException("Cannot save opponent snapshot " + target, e);
        }
    }

    public void resetPair(int pair) {
        int index = resetMatches(pair, archive.size());
        if (index < 0) return;

        try (InputArchive input = new InputArchive()) {
            input.load_from(archive.get(index).toString());
            opponents[pair].load(input);
        }

        opponents[pair].to(device, false);
        opponents[pair].eval();

        try (TensorVector parameters = opponents[pair].parameters()) {
            for (long i = 0; i < parameters.size(); i++) {
                try (Tensor parameter = parameters.get(i)) {
                    parameter.requires_grad_(false);
                }
            }
        }
    }

    public int resetMatches(int pair, int archiveSize) {
        opponentSlots[pair] = -1;
        if (archiveSize == 0 || random.nextDouble() >= probability) return -1;

        opponentSlots[pair] = 2 * pair + random.nextInt(2);

        return random.nextInt(archiveSize);
    }

    public int[] learnerMask() {
        int[] mask = new int[opponentSlots.length * 2];
        Arrays.fill(mask, 1);
        for (int slot : opponentSlots) if (slot >= 0) mask[slot] = 0;

        return mask;
    }

    public void apply(Tensor observations, MinecraftRL.LSTMState previousState, Tensor done, MinecraftRL.ActionAndValue result) {
        try (NoGradGuard guard = new NoGradGuard(); PointerScope scope = new PointerScope()) {
            for (int pair = 0; pair < opponents.length; pair++) {
                int slot = opponentSlots[pair];
                if (slot < 0) continue;

                try (Tensor obs = observations.narrow(0, slot, 1);
                     Tensor hidden = previousState.hiddenState().narrow(1, slot, 1);
                     Tensor cell = previousState.cellState().narrow(1, slot, 1);
                     MinecraftRL.LSTMState state = new MinecraftRL.LSTMState(hidden, cell);
                     Tensor terminal = done.narrow(0, slot, 1);
                     MinecraftRL.ActionAndValue action = opponents[pair].getActionAndValue(obs, state, terminal);
                     Tensor destination = result.action().narrow(0, slot, 1);
                     Tensor nextHidden = result.lstmState().hiddenState().narrow(1, slot, 1);
                     Tensor nextCell = result.lstmState().cellState().narrow(1, slot, 1)) {

                    destination.copy_(action.action());
                    nextHidden.copy_(action.lstmState().hiddenState());
                    nextCell.copy_(action.lstmState().cellState());
                }
            }
        }
    }

    @Override
    public void close() {
        for (MinecraftRL opponent : opponents) if (opponent != null) opponent.close();
    }
}
