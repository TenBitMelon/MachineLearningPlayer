package com.tenbitmelon.machinelearningplayer.models;

import com.tenbitmelon.machinelearningplayer.EvaluationConfig;
import com.tenbitmelon.machinelearningplayer.ExperimentConfig;
import com.tenbitmelon.machinelearningplayer.debugger.Debugger;
import com.tenbitmelon.machinelearningplayer.debugger.ui.controls.*;
import com.tenbitmelon.machinelearningplayer.environment.*;
import net.kyori.adventure.text.Component;
import net.kyori.adventure.text.format.NamedTextColor;
import net.minecraft.world.entity.LivingEntity;
import org.bukkit.*;
import org.bukkit.craftbukkit.entity.CraftEntity;
import org.bukkit.entity.EntityType;
import org.bytedeco.javacpp.PointerScope;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.global.torch;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;

import static com.tenbitmelon.machinelearningplayer.MachineLearningPlayer.*;

public final class EvaluationManager {

    public static final EvaluationCatalog catalog = new EvaluationCatalog(Path.of("training"));
    private static final Map<String, Loaded> loaded = new LinkedHashMap<>();
    public static boolean runEvaluation;
    public static boolean sprint;
    public static Device device;
    private static MinecraftEnvironment environment, opponentEnvironment;
    private static Participant first, second;
    private static LivingEntity dummy;
    private static boolean pending;
    private static boolean initialized;
    private static boolean pauseAfterStep;
    private static int completed;
    private static int episodeLimit;
    private static int stepLimit;
    private static String status = "Load a checkpoint with /ml load";
    private static Component lastSummary = Component.text("No evaluation match selected.");
    private static Loaded soloSelection;

    private static EvaluationConfig args;
    private static Path output = Path.of("evaluations");
    private static int matchIndex;

    public static void setupAutomatic(String id) throws IOException {
        output = Path.of("evaluations", id);
        args = EvaluationConfig.fromFile(output.resolve("args.yaml"));

        setup();

        for (var match : args.matches) {
            for (var model : List.of(match.first, match.second)) {
                if (!loaded.containsKey(model.alias()))
                    load(model.alias(), model.experimentId, model.checkpoint);
            }
        }
    }

    public static void setup() {
        setup(new ExperimentConfig());
    }

    public static void setup(ExperimentConfig source) {
        if (environment != null) return;
        if (CURRENT_MODE == Mode.TRAINING) throw new IllegalStateException("Restart the server to change modes.");

        device = new Device("cuda:0");

        environment = new MinecraftEnvironment(source);
        opponentEnvironment = new MinecraftEnvironment(source);

        dummy = (LivingEntity) ((CraftEntity) WORLD.spawnEntity(new Location(WORLD,
            environment.centerPosition.x, 12, environment.centerPosition.z), EntityType.ARMOR_STAND)).getHandle();
        dummy.setInvulnerable(true);
        environment.setTarget(dummy);
        opponentEnvironment.setTarget(dummy);

        if (environment.isReady()) environment.reset();
        if (opponentEnvironment.isReady()) opponentEnvironment.reset();

        Debugger.mainDebugWindow.addControl(new TextControl("Evaluation Manager", "--------------------------------"));
        Debugger.mainDebugWindow.addControl(new VariableControl(Component.text("Evaluation"), () -> status));
        Debugger.mainDebugWindow.addControl(new VariableControl(Component.text("Loaded checkpoints"), EvaluationManager::loadedModels));
        Debugger.mainDebugWindow.addControl(new BooleanControl(Component.text("Run Evaluation"), () -> runEvaluation, v -> {
            try {
                setRunning(v);
            } catch (IllegalStateException e) {
                status = e.getMessage();
            }
        }));
        Debugger.mainDebugWindow.addControl(new BooleanControl(Component.text("Sprint"), () -> sprint, EvaluationManager::setSprint));
        Debugger.mainDebugWindow.addControl(new ButtonControl(Component.text("Run Step"), () -> {
            try {
                setRunning(true);
                pauseAfterStep = true;
            } catch (IllegalStateException e) {
                status = e.getMessage();
            }
        }));
        Debugger.mainDebugWindow.addControl(new VariableControl(Component.text("Results"), EvaluationManager::getDetailedEvaluationSummary));
    }

    private static void requireSetup() {
        if (CURRENT_MODE != Mode.EVALUATION || environment == null)
            throw new IllegalStateException("Select /ml mode eval first.");
    }

    public static void load(String alias, String experiment, int checkpoint) {
        requireSetup();
        if (loaded.containsKey(alias)) throw new IllegalArgumentException("Alias already loaded. Unload it first.");

        Path path = catalog.checkpoint(experiment, checkpoint);
        ExperimentConfig config = catalog.config(experiment);
        config.startingCheckpoint = checkpoint;
        MinecraftRL model = new MinecraftRL(config, device, false);

        try {
            model.loadCheckpoint(path);
            model.to(device, false);
            model.eval();
            loaded.put(alias, new Loaded(new EvaluationLogger.Competitor(alias, experiment, checkpoint), config, model));
        } catch (RuntimeException e) {
            model.close();
            throw e;
        }

        status = "Loaded " + experiment + "/" + checkpoint;
    }

    public static Set<String> loadedAliases() {
        return Set.copyOf(loaded.keySet());
    }

    public static Component loadedModels() {
        if (loaded.isEmpty()) return Component.text("No checkpoints loaded.");
        var result = Component.text();
        for (Loaded model : loaded.values()) {
            if (!result.children().isEmpty()) result.appendNewline();
            boolean assigned = false;
            if (soloSelection == model || (first != null && first.loaded == model)) {
                result.append(environment.agent.displayLabel());
                assigned = true;
            }
            if (second != null && second.loaded == model) {
                if (assigned) result.append(Component.text(" & "));
                result.append(opponentEnvironment.agent.displayLabel());
                assigned = true;
            }
            var id = model.identity();
            if (!assigned) result.append(Component.text(id.alias(), NamedTextColor.GRAY));
            result.append(Component.text(" = " + id.experiment() + "/" + id.checkpoint()));
        }
        return result.build();
    }

    public static void unload(String alias) {
        Loaded model = loaded.get(alias);
        if (model == null) return;
        if (soloSelection == model || (first != null && first.loaded == model) || (second != null && second.loaded == model))
            stop();
        loaded.remove(alias);
        model.model().close();
    }

    public static void startMatch(String alias, String opponent, int episodes) throws IOException {
        startMatch(alias, opponent, episodes, null);
    }

    public static void startMatch(String alias, String opponent, int episodes, LivingEntity target) throws IOException {
        requireSetup();
        Loaded a = loaded.get(alias);
        Loaded b = opponent == null ? null : loaded.get(opponent);

        if (a == null || (opponent != null && b == null))
            throw new IllegalStateException("Alias or opponent not loaded.");

        if (!environment.isReady() || !opponentEnvironment.isReady())
            throw new IllegalStateException("Evaluation agents are still spawning. Try again shortly.");

        if (episodes < 1) throw new IllegalArgumentException("Episode count must be positive.");

        if (b == null && target == null) {
            stop();
            soloSelection = a;
            episodeLimit = episodes;
            completed = 0;
            environment.agent.setEvaluationAlias(alias);
            status = "Select a solo opponent by sneak-right-clicking it.";
            return;
        }

        if (b == null && (target.isRemoved() || target.getHealth() <= 0))
            throw new IllegalArgumentException("Select a living opponent that is still present in the world.");

        stop();

        episodeLimit = episodes;
        completed = 0;
        stepLimit = b == null ? a.config().maxEnvironmentSteps : Math.min(a.config().maxEnvironmentSteps, b.config().maxEnvironmentSteps);
        if (stepLimit < 1) throw new IllegalArgumentException("Saved episode step limit must be positive.");

        environment.configureEvaluation(a.config());
        if (b != null) opponentEnvironment.configureEvaluation(b.config());

        environment.agent.getBukkitEntity().setGameMode(GameMode.SURVIVAL);
        opponentEnvironment.agent.getBukkitEntity().setGameMode(b == null ? GameMode.SPECTATOR : GameMode.SURVIVAL);

        environment.setTarget(b == null ? target : opponentEnvironment.agent);
        if (b != null && environment.agent != null) opponentEnvironment.setTarget(environment.agent);

        String id = UUID.randomUUID().toString();
        EvaluationLogger.Competitor other = b == null
            ? new EvaluationLogger.Competitor("entity:" + target.getUUID() + ":" + target.getName().getString(), "", -1)
            : b.identity();

        try {
            first = new Participant(a, environment, new EvaluationLogger(output, id, "first", a.identity(), other, stepLimit, a.config()));
            if (b != null)
                second = new Participant(b, opponentEnvironment, new EvaluationLogger(output, id, "second", b.identity(), a.identity(), stepLimit, b.config()));
        } catch (IOException | RuntimeException e) {
            stop();
            throw e;
        }

        environment.agent.setEvaluationAlias(alias);
        if (b != null) opponentEnvironment.agent.setEvaluationAlias(opponent);
        status = "Match " + id;
    }

    public static void setTarget(LivingEntity target) throws IOException {
        requireSetup();

        if ((first == null && soloSelection == null) || second != null)
            throw new IllegalStateException("Select /ml solo <model> before setting a target.");

        if (pending) throw new IllegalStateException("Pause after a full step before changing targets.");

        if (target == environment.agent || target == opponentEnvironment.agent)
            throw new IllegalArgumentException("Select an external living entity.");

        String alias = (soloSelection != null ? soloSelection : first.loaded).identity().alias();
        int remaining = Math.max(1, episodeLimit - completed);

        startMatch(alias, null, remaining, target);
    }

    public static void setRunning(boolean value) {
        if (value && first == null && !hasScheduledMatch())
            throw new IllegalStateException("Select a match with /ml match or /ml solo first.");

        if (value) pauseAfterStep = false;
        runEvaluation = value;

        if (!value) Bukkit.getServerTickManager().stopSprinting();
    }

    private static boolean hasScheduledMatch() {
        return args != null && matchIndex < args.matches.size();
    }

    public static void setSprint(boolean value) {
        sprint = value;
        if (!value) Bukkit.getServerTickManager().stopSprinting();
    }

    public static void evaluationStep() {
        if (CURRENT_MODE != Mode.EVALUATION || !runEvaluation) return;

        try {
            if (!environment.isReady() || ((args != null || second != null) && !opponentEnvironment.isReady())) {
                status = "Waiting for evaluation agents";
                Bukkit.getServerTickManager().stopSprinting();
                return;
            }
            if (first == null) {
                if (!hasScheduledMatch()) {
                    setRunning(false);
                    return;
                }
                var match = args.matches.get(matchIndex);
                LOGGER.info("Evaluation match {}/{}: {} vs {}", matchIndex + 1, args.matches.size(),
                    match.first.alias(), match.second.alias());
                startMatch(match.first.alias(), match.second.alias(), match.episodes);
                setRunning(true);
            }
            if (sprint || args != null) Bukkit.getServerTickManager().requestGameToSprint(200);
            else Bukkit.getServerTickManager().stopSprinting();

            if (!initialized) resetEpisode();

            if (!pending) {
                Action a = first.action();
                Action b = second == null ? null : second.action();

                environment.preTickStep(a);

                if (b != null) opponentEnvironment.preTickStep(b);
                pending = true;
            } else {
                StepResult a = environment.postTickStep();
                StepResult b = second == null ? null : opponentEnvironment.postTickStep();

                first.record(a);
                if (b != null) second.record(b);

                pending = false;

                if (pauseAfterStep) {
                    pauseAfterStep = false;
                    setRunning(false);
                }

                if (a.logicalOrTerminationAndTruncation() != 0 || (b != null && b.logicalOrTerminationAndTruncation() != 0) || first.length >= stepLimit) {
                    first.finish(a);
                    if (b != null) second.finish(b);

                    completed++;
                    lastSummary = matchSummary();

                    if (completed >= episodeLimit) {
                        finishMatch();
                    } else {
                        resetEpisode();
                    }
                }
            }
        } catch (Exception e) {
            LOGGER.error("Evaluation failed: {}", e);
            e.printStackTrace();
            if (args != null) Bukkit.shutdown();
            stop();
            status = "Evaluation failed: " + e.getMessage();
        }
    }

    private static void finishMatch() throws IOException {
        stop();
        status = "Evaluation complete";
        if (args == null) return;
        matchIndex++;
        if (hasScheduledMatch()) {
            setRunning(true);
            return;
        }
        Files.createFile(output.resolve("complete"));
        Bukkit.shutdown();
    }

    private static void resetEpisode() {
        if (second != null) {
            environment.setTarget(opponentEnvironment.agent);
            opponentEnvironment.setTarget(environment.agent);
        } else {
            LivingEntity target = environment.targetEntity;
            if (target.isRemoved()) throw new IllegalStateException("Solo opponent was removed. Select a new target.");

            target.setHealth(target.getMaxHealth());
            target.invulnerableTime = 0;
            if (target == dummy) {
                target.getBukkitEntity().teleport(new Location(WORLD, environment.centerPosition.x, 12, environment.centerPosition.z));
            }
        }

        environment.reset();
        if (second != null) opponentEnvironment.reset();
        first.reset();
        if (second != null) second.reset();

        initialized = true;
        pending = false;

        status = "Episodes " + completed + "/" + episodeLimit;
    }

    public static void resetEnvironments() {
        if (first == null) {
            lastSummary = Component.text("No evaluation match selected.");
            return;
        }

        String alias = first.loaded.identity().alias();
        String opponent = second == null ? null : second.loaded.identity().alias();

        LivingEntity target = environment.targetEntity;
        int episodes = episodeLimit;

        try {
            startMatch(alias, opponent, episodes, target);
            if (environment.isReady() && (second == null || opponentEnvironment.isReady()))
                resetEpisode();

        } catch (IOException | RuntimeException e) {
            stop();
            status = "Could not reset evaluation: " + e.getMessage();
        }
    }

    public static void stop() {
        runEvaluation = false;
        Bukkit.getServerTickManager().stopSprinting();

        if (environment != null && environment.agent != null) environment.agent.actionPack.stopAll();
        if (opponentEnvironment != null && opponentEnvironment.agent != null)
            opponentEnvironment.agent.actionPack.stopAll();

        if (first != null) {
            lastSummary = matchSummary();
            first.close();
            first = null;
        }
        if (second != null) {
            second.close();
            second = null;
        }

        if (environment != null && environment.agent != null) environment.agent.setEvaluationAlias(null);
        if (opponentEnvironment != null && opponentEnvironment.agent != null)
            opponentEnvironment.agent.setEvaluationAlias(null);
        soloSelection = null;
        pending = false;
        initialized = false;
        pauseAfterStep = false;
        status = "Evaluation stopped";
    }

    public static void shutdown() {
        if (environment == null) return;

        stop();
        loaded.values().forEach(v -> v.model().close());
        loaded.clear();

        if (dummy != null) dummy.getBukkitEntity().remove();
        if (device != null) {
            device.close();
            device = null;
        }
    }

    private static Component matchSummary() {
        Component a = first.env.agent.displayLabel();
        Component b = second == null ? Component.text(first.logger.opponentAlias()) : second.env.agent.displayLabel();
        var result = Component.text().append(a).append(Component.text(" vs ")).append(b)
            .append(Component.text(": " + first.logger.statistics()));
        if (second != null) result.appendNewline().append(b).append(Component.text(" vs ")).append(a)
            .append(Component.text(": " + second.logger.statistics()));
        return result.build();
    }

    public static Component getDetailedEvaluationSummary() {
        if (soloSelection != null) return Component.text(status + " ").append(environment.agent.displayLabel());
        return Component.text(status).appendNewline().append(first == null ? lastSummary : matchSummary());
    }

    public static MinecraftEnvironment getEnvironment() {return environment;}

    private record Loaded(EvaluationLogger.Competitor identity, ExperimentConfig config, MinecraftRL model) {}

    private static final class Participant implements AutoCloseable {
        final Loaded loaded;
        final MinecraftEnvironment env;
        final EvaluationLogger logger;
        MinecraftRL.LSTMState state;
        LoggedStatistics stats = new LoggedStatistics();
        int length;
        double reward;

        Participant(Loaded loaded, MinecraftEnvironment env, EvaluationLogger logger) {
            this.loaded = loaded;
            this.env = env;
            this.logger = logger;
        }

        void reset() {
            if (state != null) state.close();

            try (TensorOptions options = new TensorOptions(device)) {
                long[] shape = {loaded.model().getLSTMLayers(), 1, loaded.model().getLSTMHiddenSize()};
                state = new MinecraftRL.LSTMState(torch.zeros(shape, options), torch.zeros(shape, options));
            }

            stats = new LoggedStatistics();
            length = 0;
            reward = 0;
        }

        Action action() {
            try (NoGradGuard guard = new NoGradGuard(); PointerScope scope = new PointerScope()) {
                Tensor obsCpu = VectorStepResult.createObservationTensor(new Observation[]{env.getObservation()});
                Tensor obs = obsCpu.to(device, torch.ScalarType.Float);
                TensorOptions options = new TensorOptions(device);
                Tensor done = torch.zeros(new long[]{1}, options);
                Tensor server = torch.zeros(new long[]{1, ServerObservation.SERVER_OBSERVATION_SPACE_SIZE}, options);

                MinecraftRL.ActionAndValue result = loaded.model().getActionAndValue(obs, server, state, done);
                Tensor action = result.action().cpu();

                state.copy_(result.lstmState());
                float[] values = new float[Action.ACTION_SPACE_SIZE];
                action.data_ptr_float().get(values);

                action.close();
                result.close();
                server.close();
                done.close();
                options.close();
                obs.close();
                obsCpu.close();

                return new Action(values, 0);
            }
        }

        void record(StepResult result) {
            stats.add(result.stats());
            reward += result.reward();
            length++;
        }

        void finish(StepResult result) throws IOException {
            logger.episode(reward, length, stats, result.outcome(), result.myHealth(), result.targetHealth());
        }

        @Override
        public void close() {
            if (state != null) {
                state.close();
                state = null;
            }
            try {
                logger.close();
            } catch (IOException e) {
                LOGGER.error("Cannot close evaluation logs: {}", e.getMessage());
            }
        }
    }
}
