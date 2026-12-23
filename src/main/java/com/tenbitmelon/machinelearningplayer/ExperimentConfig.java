package com.tenbitmelon.machinelearningplayer;

import com.tenbitmelon.machinelearningplayer.environment.MinecraftEnvironment.RewardValues;
import com.tenbitmelon.machinelearningplayer.models.HistoricalOpponentPool;
import org.yaml.snakeyaml.DumperOptions;
import org.yaml.snakeyaml.LoaderOptions;
import org.yaml.snakeyaml.TypeDescription;
import org.yaml.snakeyaml.Yaml;
import org.yaml.snakeyaml.constructor.Constructor;
import org.yaml.snakeyaml.nodes.MappingNode;
import org.yaml.snakeyaml.nodes.Node;
import org.yaml.snakeyaml.nodes.NodeId;
import org.yaml.snakeyaml.nodes.ScalarNode;
import org.yaml.snakeyaml.nodes.SequenceNode;
import org.yaml.snakeyaml.nodes.Tag;
import org.yaml.snakeyaml.representer.Representer;

import javax.annotation.Nullable;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.*;
import java.util.function.Consumer;
import java.util.logging.Logger;

public class ExperimentConfig {

    /**
     * Toggle learning rate annealing for policy and value networks.
     */
    public final boolean annealLr = false;
    /**
     * The number of mini-batches.
     */
    public final int numMinibatches = 4;
    /**
     * The K epochs to update the policy.
     * > 0
     */
    public final int updateEpochs = 4;
    /**
     * Toggles advantages normalization.
     */
    public final boolean normAdv = true;
    /**
     * The surrogate clipping coefficient.
     */
    public final float clipCoef = 0.2f;
    /**
     * Toggles whether to use a clipped loss for the value function, as per the paper.
     */
    public final boolean clipVloss = true;
    /**
     * Coefficient of the value function.
     */
    public final float vfCoef = 0.5f;
    /**
     * The maximum norm for the gradient clipping.
     */
    public final float maxGradNorm = 0.5f;
    /**
     * The target KL divergence threshold. Can be null if not used.
     */
    @Nullable
    public final Float targetKl = 0.02f;
    /**
     * The learning rate of the optimizer.
     */
    public float learningRate = 0.0003f;
    /**
     * The discount factor gamma.
     */
    public float gamma = 0.99f;
    /**
     * The lambda for the general advantage estimation.
     */
    public float gaeLambda = 0.95f;
    /**
     * Coefficient of the entropy.
     */
    public float entCoef = 0.01f;
    /**
     * Identifies the directory holding this run's configuration, logs, and checkpoints.
     */
    public String experimentId = UUID.randomUUID().toString();
    /**
     * The number of parallel game environments.
     */
    public int numEnvs = 32;
    /**
     * The number of steps to run in each environment per policy rollout.
     */
    public int numSteps = 200;
    /**
     * The number of steps to run in each environment before truncating the episode.
     */
    public int maxEnvironmentSteps = 600;
    /**
     * The batch size (computed in runtime, e.g., numEnvs * numSteps).
     * Initialized to 0 or a sensible default, will be calculated later.
     */
    public int batchSize = numEnvs * numSteps;
    /**
     * The total number of training iterations to complete.
     * When starting from a checkpoint, will train from starting checkpoint to this number.
     * One iteration is numEnvs * numSteps steps.
     */
    public int numIterations = 10000;
    /**
     * The checkpoint to start from.
     * Training resumes at the following iteration; null starts at iteration 1.
     */
    @Nullable
    public Integer startingCheckpoint = null;
    /**
     * Checkpoint interval in iterations.
     */
    public int checkpointInterval = 100;
    /**
     * Probability per duel of using a frozen historical opponent.
     */
    public double historicalOpponentProbability = 0.3;
    /**
     * Save an opponent snapshot after this many completed PPO iterations.
     */
    public int snapshotInterval = 100;

    /**
     * Feature flags for enabling or disabling specific features in the experiment.
     */
    public Set<FeatureFlag> featureFlags = EnumSet.noneOf(FeatureFlag.class);
    /**
     * Reward weights for the environment
     */
    public RewardValues rewards = new RewardValues();
    /**
     * External match historical snapshots to train against
     */
    public HistoricalOpponentPool.HistoricalOpponent[] historicalOpponents = new HistoricalOpponentPool.HistoricalOpponent[0];


    public ExperimentConfig() {}

    public static ExperimentConfig fromFile(String filePath) {
        return fromFile(filePath, warning -> Logger.getLogger(ExperimentConfig.class.getName()).warning(warning));
    }

    public static ExperimentConfig fromFile(String filePath, Consumer<String> warning) {
        if (filePath == null || filePath.isEmpty()) {
            throw new IllegalArgumentException("File path cannot be null or empty");
        }
        try {
            String yamlContent = Files.readString(Path.of(filePath));

            LoaderOptions loaderOptions = new LoaderOptions();
            Constructor constructor = new Constructor(ExperimentConfig.class, loaderOptions) {
                {
                    yamlClassConstructors.put(NodeId.mapping, new ConstructMapping() {
                        @Override
                        public Object construct(Node node) {
                            if (ExperimentConfig.class.equals(node.getType())) {
                                for (var entry : ((MappingNode) node).getValue()) {
                                    if (entry.getKeyNode() instanceof ScalarNode key
                                        && "featureFlags".equals(key.getValue())
                                        && entry.getValueNode() instanceof SequenceNode flags) {
                                        flags.getValue().removeIf(flag -> {
                                            if (!(flag instanceof ScalarNode scalar)) return false;
                                            try {
                                                FeatureFlag.valueOf(scalar.getValue());
                                                return false;
                                            } catch (IllegalArgumentException e) {
                                                warning.accept("Warning: ignoring unknown feature flag '"
                                                    + scalar.getValue() + "' in " + filePath + "; continuing loading.");
                                                return true;
                                            }
                                        });
                                    }
                                }
                            }
                            if (RewardValues.class.equals(node.getType())) {
                                Map<Object, Object> map = constructMapping((MappingNode) node);
                                return new RewardValues(map);
                            } else if (HistoricalOpponentPool.HistoricalOpponent.class.equals(node.getType())) {
                                Map<Object, Object> map = constructMapping((MappingNode) node);
                                return new HistoricalOpponentPool.HistoricalOpponent(map);
                            }
                            return super.construct(node);
                        }
                    });
                }
            };

            TypeDescription configDescription = new TypeDescription(ExperimentConfig.class);
            configDescription.addPropertyParameters("featureFlags", FeatureFlag.class);
            constructor.addTypeDescription(configDescription);

            Yaml yaml = new Yaml(constructor);
            ExperimentConfig config = yaml.load(yamlContent);
            if (config == null) {
                throw new IllegalArgumentException("Configuration file was empty: " + filePath);
            }
            if (config.rewards == null) {
                config.rewards = new RewardValues();
            }
            if (config.checkpointInterval <= 0) {
                config.checkpointInterval = 100;
            }
            if (config.batchSize <= 0) {
                config.batchSize = config.numEnvs * config.numSteps;
            }
            if (!Double.isFinite(config.historicalOpponentProbability)
                || config.historicalOpponentProbability < 0 || config.historicalOpponentProbability > 1) {
                config.historicalOpponentProbability = 0.2;
            }
            if (config.snapshotInterval <= 0) {
                config.snapshotInterval = 100;
            }
            return config;

        } catch (IOException e) {
            throw new RuntimeException("Failed to read the configuration file: " + filePath, e);
        }
    }

    public int firstTrainingIteration() {
        return (startingCheckpoint == null ? 0 : startingCheckpoint) + 1;
    }

    public void save() {
        String filePath = "training/" + this.experimentId + "/args.yaml";
        try {
            Path filePathPath = Path.of(filePath);
            Files.createDirectories(filePathPath.getParent());

            DumperOptions options = new DumperOptions();
            options.setDefaultFlowStyle(DumperOptions.FlowStyle.BLOCK);
            options.setPrettyFlow(true);
            Representer representer = new Representer(options) {
                {
                    addClassTag(ExperimentConfig.class, Tag.MAP);
                    addClassTag(FeatureFlag.class, Tag.STR);

                    this.representers.put(RewardValues.class, data ->
                        representMapping(Tag.MAP,
                            ((RewardValues) data).toMap(),
                            DumperOptions.FlowStyle.BLOCK)
                    );

                    this.representers.put(HistoricalOpponentPool.HistoricalOpponent.class, data ->
                        representMapping(Tag.MAP,
                            ((HistoricalOpponentPool.HistoricalOpponent) data).toMap(),
                            DumperOptions.FlowStyle.BLOCK)
                    );

                    this.multiRepresenters.put(Set.class, data ->
                        representSequence(Tag.SEQ, (Set<?>) data, DumperOptions.FlowStyle.BLOCK)
                    );
                }
            };

            Yaml yaml = new Yaml(representer, options);
            String yamlContent = yaml.dump(this);
            Files.writeString(filePathPath, yamlContent);
        } catch (IOException e) {
            throw new RuntimeException("Failed to write the configuration file: " + filePath, e);
        }


    }

    @Override
    public String toString() {
        return "ExperimentConfig{" +
            "annealLr=" + annealLr +
            ", numMinibatches=" + numMinibatches +
            ", updateEpochs=" + updateEpochs +
            ", normAdv=" + normAdv +
            ", clipCoef=" + clipCoef +
            ", clipVloss=" + clipVloss +
            ", vfCoef=" + vfCoef +
            ", maxGradNorm=" + maxGradNorm +
            ", targetKl=" + targetKl +
            ", learningRate=" + learningRate +
            ", gamma=" + gamma +
            ", gaeLambda=" + gaeLambda +
            ", entCoef=" + entCoef +
            ", experimentId='" + experimentId + '\'' +
            ", numEnvs=" + numEnvs +
            ", numSteps=" + numSteps +
            ", maxEnvironmentSteps=" + maxEnvironmentSteps +
            ", batchSize=" + batchSize +
            ", numIterations=" + numIterations +
            ", startingCheckpoint=" + startingCheckpoint +
            ", checkpointInterval=" + checkpointInterval +
            ", historicalOpponentProbability=" + historicalOpponentProbability +
            ", snapshotInterval=" + snapshotInterval +
            ", featureFlags=" + featureFlags +
            ", rewards=" + rewards +
            ", historicalOpponents=" + Arrays.toString(historicalOpponents) +
            '}';
    }

    public enum FeatureFlag {
        LAYER_NORM,
        LEAK_PROBE,
        ALLOCATOR_SNAPSHOT,
        MINIMAL_LOGGING,
        SKIP_PHYSICAL_BYTES,
        DEBUG_REPEATABILITY_TEST,
    }
}
