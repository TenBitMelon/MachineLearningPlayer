package com.tenbitmelon.machinelearningplayer;

import com.tenbitmelon.machinelearningplayer.environment.MinecraftEnvironment.RewardValues;
import org.yaml.snakeyaml.DumperOptions;
import org.yaml.snakeyaml.LoaderOptions;
import org.yaml.snakeyaml.TypeDescription;
import org.yaml.snakeyaml.Yaml;
import org.yaml.snakeyaml.constructor.AbstractConstruct;
import org.yaml.snakeyaml.constructor.Constructor;
import org.yaml.snakeyaml.nodes.*;
import org.yaml.snakeyaml.representer.Representer;

import javax.annotation.Nullable;
import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.EnumSet;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Set;
import java.util.UUID;

public class ExperimentConfig {

    /**
     * The learning rate of the optimizer.
     */
    public final float learningRate = 1.8e-4f;
    /**
     * Toggle learning rate annealing for policy and value networks.
     */
    public final boolean annealLr = false;
    /**
     * The discount factor gamma.
     */
    public final float gamma = 0.99f;
    /**
     * The lambda for the general advantage estimation.
     */
    public final float gaeLambda = 0.95f;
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
     * Coefficient of the entropy.
     */
    public final float entCoef = 0.01f;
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
    /** Identifies the directory holding this run's configuration, logs, and checkpoints. */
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
     * The number of iterations to run. One iteration is numEnvs * numSteps steps.
     */
    public int numIterations = 10000;
    /**
     * The checkpoint to start from.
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
    public double historicalOpponentProbability = 0.2;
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

    public ExperimentConfig() {}

    public static ExperimentConfig fromFile(String filePath) {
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
                            if (RewardValues.class.equals(node.getType())) {
                                Map<Object, Object> map = constructMapping((MappingNode) node);
                                return new RewardValues(map);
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

    /** Copy inference settings for evaluation with a different environment count. */
    public ExperimentConfig copyWithNumEnvs(int newNumEnvs) {
        ExperimentConfig c = new ExperimentConfig();
        c.experimentId = experimentId;
        c.numEnvs = newNumEnvs;
        c.numSteps = numSteps;
        c.maxEnvironmentSteps = maxEnvironmentSteps;
        c.numIterations = numIterations;
        c.startingCheckpoint = startingCheckpoint;
        c.checkpointInterval = checkpointInterval;
        c.historicalOpponentProbability = historicalOpponentProbability;
        c.snapshotInterval = snapshotInterval;
        c.batchSize = newNumEnvs * numSteps;
        c.featureFlags = EnumSet.copyOf(featureFlags.isEmpty()
            ? EnumSet.noneOf(FeatureFlag.class) : featureFlags);
        c.rewards = rewards;
        return c;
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
            "learningRate=" + learningRate +
            ", annealLr=" + annealLr +
            ", gamma=" + gamma +
            ", gaeLambda=" + gaeLambda +
            ", numMinibatches=" + numMinibatches +
            ", updateEpochs=" + updateEpochs +
            ", normAdv=" + normAdv +
            ", clipCoef=" + clipCoef +
            ", clipVloss=" + clipVloss +
            ", entCoef=" + entCoef +
            ", vfCoef=" + vfCoef +
            ", maxGradNorm=" + maxGradNorm +
            ", targetKl=" + targetKl +
            ", numEnvs=" + numEnvs +
            ", numSteps=" + numSteps +
            ", maxEnvironmentSteps=" + maxEnvironmentSteps +
            ", batchSize=" + batchSize +
            ", numIterations=" + numIterations +
            ", startingCheckpoint=" + startingCheckpoint +
            ", checkpointInterval=" + checkpointInterval +
            ", historicalOpponentProbability=" + historicalOpponentProbability +
            ", snapshotInterval=" + snapshotInterval +
            '}';
    }

    public enum FeatureFlag {
        HEIGHT_MAP_CONV,
        LSTM_SIZE_128,
        LAYER_NORM,
        LEAK_PROBE,
        ALLOCATOR_SNAPSHOT,
        MINIMAL_LOGGING,
        /** Skip the whole update loop, leaving only rollout collectio . */
        PPO_NO_UPDATE,
        /** Skip the per-timestep LSTM recurrence in the forward pass */
        PPO_NO_LSTM,
        /** Skip {@code loss.backward()}, keeping the forward pass and the loss */
        PPO_NO_BACKWARD,
        /** Skip {@code optimizer.step()} */
        PPO_NO_OPTIMIZER_STEP,
        /** Build each minibatch by slicing a buffer */
        PPO_NO_GATHER,
        /** Run one update epoch instead of {@code updateEpochs}. */
        PPO_SINGLE_EPOCH
    }
}
