package com.tenbitmelon.machinelearningplayer.models;

import com.tenbitmelon.machinelearningplayer.ExperimentConfig;
import com.tenbitmelon.machinelearningplayer.environment.StepResult;
import org.bytedeco.javacpp.PointerScope;
import org.bytedeco.pytorch.*;

import javax.annotation.Nullable;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;

public final class HistoricalOpponentPool implements AutoCloseable {

    private final ExperimentConfig args;
    private final Device device;
    private final List<Path> archive = new ArrayList<>();
    private final Map<Path, HistoricalMatchStats> snapshotOutcomes = new LinkedHashMap<>();
    private final int[] opponentSnapshots;
    private final MinecraftRL[] opponents;
    private final MinecraftRL.FrozenActor[] actors;
    private final int[] opponentSlots;
    private final Random random;
    private double[] cumulativeWeights = new double[0];

    public HistoricalOpponentPool(ExperimentConfig args, Device device) {
        this(args, device, Path.of("training", args.experimentId, "model_files"));
    }

    HistoricalOpponentPool(ExperimentConfig args, Device device, Path directory) {
        this.args = args;
        this.device = device;
        this.random = new Random();

        if (args.numEnvs <= 0 || args.numEnvs % 2 != 0 || !Double.isFinite(args.historicalOpponentProbability)
            || args.historicalOpponentProbability < 0 || args.historicalOpponentProbability > 1) {
            throw new IllegalArgumentException("Expected even positive numEnvs and a probability in [0, 1]");
        }

        opponentSnapshots = new int[args.numEnvs / 2];
        opponentSlots = new int[args.numEnvs / 2];
        Arrays.fill(opponentSnapshots, -1);
        Arrays.fill(opponentSlots, -1);

        opponents = new MinecraftRL[args.numEnvs / 2];
        actors = new MinecraftRL.FrozenActor[opponents.length];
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
        introducePending(args.firstTrainingIteration());
    }

    private static long snapshotIteration(Path path) {
        String name = path.getFileName().toString();
        return Long.parseLong(name.substring(0, name.length() - 3));
    }

    static double[] weights(List<Path> snapshots) {
        // Ranks training iteration meaning the same iterations gets the same weight.
        long[] rounds = snapshots.stream().mapToLong(HistoricalOpponentPool::snapshotIteration)
            .distinct().sorted().toArray();
        double[] cumulative = new double[snapshots.size()];
        double sum = 0;

        for (int i = 0; i < snapshots.size(); i++) {
            int rank = Arrays.binarySearch(rounds, snapshotIteration(snapshots.get(i)));
            sum += Math.sqrt(rank + 1.0 / rounds.length);
            cumulative[i] = sum;
        }

        return cumulative;
    }

    public void capture(Path target, int iteration) {
        if (args.historicalOpponentProbability == 0 || args.snapshotInterval <= 0
            || iteration % args.snapshotInterval != 0 || archive.contains(target)) return;

        archive.add(target);
    }

    public void introducePending(int iteration) {
        for (HistoricalOpponent historicalOpponent : args.historicalOpponents) {
            if (historicalOpponent.introductionIteration > iteration) continue;
            if (archive.contains(historicalOpponent.target)) continue;

            archive.add(historicalOpponent.target);
        }
    }

    public void resetPair(int pair) {
        int index = resetMatches(pair);
        if (index < 0) return;

        try (InputArchive input = new InputArchive()) {
            input.load_from(archive.get(index).toString());
            opponentSnapshots[pair] = index;
            opponents[pair].load(input);
        }

        opponents[pair].to(device, false);
        opponents[pair].eval();
        if (actors[pair] != null) actors[pair].close();
        actors[pair] = opponents[pair].fuseActor();

        try (TensorVector parameters = opponents[pair].parameters()) {
            for (long i = 0; i < parameters.size(); i++) {
                try (Tensor parameter = parameters.get(i)) {
                    parameter.requires_grad_(false);
                }
            }
        }
    }

    public int resetMatches(int pair) {
        opponentSlots[pair] = -1;
        opponentSnapshots[pair] = -1;
        if (archive.isEmpty() || random.nextDouble() >= args.historicalOpponentProbability) return -1;

        opponentSlots[pair] = 2 * pair + random.nextInt(2);

        if (cumulativeWeights.length != archive.size()) cumulativeWeights = weights(archive);
        double sample = random.nextDouble() * cumulativeWeights[cumulativeWeights.length - 1];
        int index = Arrays.binarySearch(cumulativeWeights, sample);
        return index >= 0 ? index : -index - 1;
    }

    public int[] learnerMask() {
        int[] mask = new int[opponentSlots.length * 2];
        Arrays.fill(mask, 1);
        for (int slot : opponentSlots) if (slot >= 0) mask[slot] = 0;

        return mask;
    }

    public void applyResult(int pair, @Nullable StepResult.Outcome outcome) {
        if (opponentSlots[pair] != -1) {
            snapshotOutcomes.computeIfAbsent(archive.get(opponentSnapshots[pair]),
                ignored -> new HistoricalMatchStats()).record(outcome, opponentSlots[pair] == pair * 2);
        }

        resetPair(pair);
    }

    public void logResults(TrainingLogger logger, int learnerIteration) throws IOException {
        String thisModel = args.experimentId + "@" + learnerIteration;
        for (Map.Entry<Path, HistoricalMatchStats> entry : snapshotOutcomes.entrySet()) {
            String thatModel = entry.getKey().getParent().getParent().getFileName().toString() + "@" + snapshotIteration(entry.getKey());
            logger.logHistoricalMatches(thisModel, thatModel, entry.getValue());
        }
        snapshotOutcomes.clear();
    }

    public void apply(Tensor observations, MinecraftRL.LSTMState maskedState, MinecraftRL.ActionAndValue result) {
        try (NoGradGuard guard = new NoGradGuard(); PointerScope scope = new PointerScope()) {
            for (int pair = 0; pair < opponents.length; pair++) {
                int slot = opponentSlots[pair];
                if (slot < 0) continue;

                try (Tensor obs = observations.narrow(0, slot, 1);
                     Tensor hidden = maskedState.hiddenState().narrow(1, slot, 1);
                     Tensor cell = maskedState.cellState().narrow(1, slot, 1);
                     MinecraftRL.LSTMState state = new MinecraftRL.LSTMState(hidden, cell);
                     MinecraftRL.ActionAndLSTM action = opponents[pair].historicalStep(obs, state, actors[pair]);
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
        for (MinecraftRL.FrozenActor actor : actors) if (actor != null) actor.close();
        for (MinecraftRL opponent : opponents) if (opponent != null) opponent.close();
    }

    public record HistoricalOpponent(Path target, int introductionIteration) {
        public HistoricalOpponent(Map<Object, Object> map) {
            this(
                Path.of((String) map.get("target")),
                (Integer) map.getOrDefault("introductionIteration", 1)
            );
        }

        public Map<String, Object> toMap() {
            Map<String, Object> map = new HashMap<>();
            map.put("target", target.toString());
            map.put("introductionIteration", introductionIteration);
            return map;
        }
    }
}
