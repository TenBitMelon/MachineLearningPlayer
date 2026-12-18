package com.tenbitmelon.machinelearningplayer.models;

import com.tenbitmelon.machinelearningplayer.ExperimentConfig;
import com.tenbitmelon.machinelearningplayer.MachineLearningPlayer;
import com.tenbitmelon.machinelearningplayer.debugger.Debugger;
import com.tenbitmelon.machinelearningplayer.debugger.LeakLogger;
import com.tenbitmelon.machinelearningplayer.debugger.ui.controls.BooleanControl;
import com.tenbitmelon.machinelearningplayer.debugger.ui.controls.ButtonControl;
import com.tenbitmelon.machinelearningplayer.debugger.ui.controls.CounterControl;
import com.tenbitmelon.machinelearningplayer.debugger.ui.controls.VariableControl;
import com.tenbitmelon.machinelearningplayer.environment.*;
import net.kyori.adventure.text.Component;
import org.bukkit.Bukkit;
import org.bytedeco.javacpp.Pointer;
import org.bytedeco.javacpp.PointerScope;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.cuda.CUDAAllocator;
import org.bytedeco.pytorch.cuda.DeviceStats;
import org.bytedeco.pytorch.global.torch;
import org.bytedeco.pytorch.global.torch_cuda;

import javax.annotation.Nullable;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.Map;

import static com.tenbitmelon.machinelearningplayer.MachineLearningPlayer.CURRENT_MODE;
import static com.tenbitmelon.machinelearningplayer.MachineLearningPlayer.LOGGER;
import static com.tenbitmelon.machinelearningplayer.util.Utils.tensorString;

public class TrainingManager {

    private static final Scalar SCALAR_ONE = new Scalar(1.0);
    private static final Scalar SCALAR_1E_8 = new Scalar(1e-8);
    private static final Scalar SCALAR_0_5 = new Scalar(0.5);
    private static final Map<String, Object> logMap = new HashMap<>();
    static public boolean runTraining = false;
    static public boolean sprint = false;
    public static Device device;
    public static int iteration = 1;
    /** Shape: [numEnvs] */
    public static Tensor zerosLikeNumEnvs;
    /** Shape: [numEnvs] */
    public static Tensor onesLikeNumEnvs;
    public static ExperimentConfig args = new ExperimentConfig();
    public static Curriculum curriculum = new Curriculum();
    public static boolean quitOnFinish = false;
    static SyncedVectorEnvironment environment;
    static MinecraftRL model;
    static HistoricalOpponentPool historicalOpponents;
    static MinecraftRL.LSTMState initialLSTMState;
    static MinecraftRL.LSTMState nextLstmState;
    static VectorResetResult resetResult;
    static AdamOptions adamOptions;
    static Adam optimizer;
    static long iterationStartTime = System.currentTimeMillis();
    static int step = 0;
    static String logText = "";
    static TrainingLogger trainingLogger;
    static LeakLogger leakLogger;
    static TensorVector modelParameters;
    // Pre computes:
    private static Scalar SCALAR_GAMMA = new Scalar(0.99f);
    private static Scalar SCALAR_GAMMA_GAE_LAMBDA = new Scalar(0.99f * 0.95f);
    private static Scalar SCALAR_NUM_ENVS = new Scalar(32);
    private static Scalar SCALAR_BATCH_SIZE = new Scalar(32 * 200);
    private static Scalar SCALAR_CLIP_COEF = new Scalar(0.2f);
    private static ScalarOptional SCALAR_1_SUB_CLIP_COEF = new ScalarOptional(new Scalar(1.0 - 0.2f));
    private static ScalarOptional SCALAR_1_ADD_CLIP_COEF = new ScalarOptional(new Scalar(1.0 + 0.2f));
    private static ScalarOptional SCALAR_NEG_CLIP_COEF = new ScalarOptional(new Scalar(-0.2f));
    private static ScalarOptional SCALAR_OPT_CLIP_COEF = new ScalarOptional(new Scalar(0.2f));
    //
    private static Scalar SCALAR_ENT_COEF = new Scalar(0.01f);
    private static Scalar SCALAR_VF_COEF = new Scalar(0.5f);
    private static boolean scalarsInitialized = false;
    /** Shape: [numEnvs, Observation.OBSERVATION_SPACE_SIZE] */
    private static Tensor nextObs;
    /** Shape: [numEnvs, ServerObservation.SERVER_OBSERVATION_SPACE_SIZE] */
    private static Tensor nextServerObs;
    /** Shape: [numSteps, numEnvs, Observation.OBSERVATION_SPACE_SIZE] */
    private static Tensor observations;
    /** Shape: [numSteps, numEnvs, ServerObservation.SERVER_OBSERVATION_SPACE_SIZE] */
    private static Tensor serverObservations;
    /** Shape: [numSteps, numEnvs, Action.ACTION_SPACE_SIZE] */
    private static Tensor actions;
    /** Shape: [numSteps, numEnvs] */
    private static Tensor logprobs;
    /** Shape: [numSteps, numEnvs] */
    private static Tensor rewards;
    /** Shape: [numSteps, numEnvs] */
    private static Tensor dones;
    /** Shape: [numSteps, numEnvs] */
    private static Tensor terminations;
    /** Shape: [numSteps, numEnvs] */
    private static Tensor truncations;
    /** Shape: [numSteps, numEnvs] */
    private static Tensor valuesPreReset;
    /** Shape: [numSteps, numEnvs] */
    private static Tensor values;
    /** Shape: [numEnvs] */
    private static Tensor nextTermination;
    /** Shape: [numEnvs] */
    private static Tensor nextTruncation;
    /** Shape: [numEnvs] */
    @Nullable
    private static Tensor nextValuePreReset;
    /** Shape: [numEnvs] */
    private static Tensor nextDone;
    /** Shape: [numSteps, numEnvs] */
    private static Tensor advantages;
    /** Shape: [numSteps, numEnvs] */
    private static Tensor learnerMasks;
    /** Shape: [numSteps, numEnvs, Action.ACTION_SPACE_SIZE] */
    private static Tensor rotationStds;
    /** Shape: [numSteps, numEnvs, Action.SIZE_LOOK_CHANGE] */
    private static Tensor actionEntropies;
    private static boolean runningInnerLoop = false;
    private static boolean needsPostTickStep = false;
    private static int numTerminations = 0;
    private static int numTruncations = 0;
    private static LoggedStatistics accumulatedStatistics = new LoggedStatistics();
    private static Tensor[] observationViews;
    private static Tensor[] serverObservationViews;
    private static Tensor[] terminationViews;
    private static Tensor[] truncationViews;
    private static Tensor[] doneViews;
    private static Tensor[] valuePreResetViews;
    private static Tensor[] actionViews;
    private static Tensor[] logprobViews;
    private static Tensor[] learnerMaskViews;
    private static Tensor[] valueViews;
    private static Tensor[] rotationStdViews;
    private static Tensor[] actionEntropyViews;

    public static void setup() {
        // TODO: torch.cuda.amp.autocast for mixed precision training
        // TODO: gradient scaling

        // TODO: Use pinned memory for a lot of this
        args.save();

        initScalars(args);
        LOGGER.info("PPO settings gamma={} gaeLambda={} learningRate={} entCoef={}",
            args.gamma, args.gaeLambda, args.learningRate, args.entCoef);

        device = new Device("cuda:0");
        trainingLogger = new TrainingLogger(args);
        leakLogger = new LeakLogger(args);

        model = new MinecraftRL(args, device);
        model.loadCheckpoint(args.startingCheckpoint);
        model.to(device, false);
        modelParameters = model.parameters();
        environment = new SyncedVectorEnvironment(args);
        historicalOpponents = new HistoricalOpponentPool(args, device);

        adamOptions = new AdamOptions(args.learningRate);
        adamOptions.eps().put(1e-5);
        optimizer = new Adam(modelParameters, adamOptions);

        TensorOptions deviceTensorOptions = new TensorOptions(device);
        observations = torch.zeros(new long[]{args.numSteps, args.numEnvs, Observation.OBSERVATION_SPACE_SIZE}, deviceTensorOptions);
        serverObservations = torch.zeros(new long[]{args.numSteps, args.numEnvs, ServerObservation.SERVER_OBSERVATION_SPACE_SIZE}, deviceTensorOptions);
        actions = torch.zeros(new long[]{args.numSteps, args.numEnvs, Action.ACTION_SPACE_SIZE}, deviceTensorOptions);
        logprobs = torch.zeros(new long[]{args.numSteps, args.numEnvs}, deviceTensorOptions);
        rewards = torch.zeros(new long[]{args.numSteps, args.numEnvs}, deviceTensorOptions);
        learnerMasks = torch.ones(new long[]{args.numSteps, args.numEnvs}, deviceTensorOptions);
        dones = torch.zeros(new long[]{args.numSteps, args.numEnvs}, deviceTensorOptions);
        terminations = torch.zeros(new long[]{args.numSteps, args.numEnvs}, deviceTensorOptions);
        valuesPreReset = torch.zeros(new long[]{args.numSteps, args.numEnvs}, deviceTensorOptions);
        truncations = torch.zeros(new long[]{args.numSteps, args.numEnvs}, deviceTensorOptions);
        values = torch.zeros(new long[]{args.numSteps, args.numEnvs}, deviceTensorOptions);

        observationViews = createStepViews(observations);
        serverObservationViews = createStepViews(serverObservations);
        terminationViews = createStepViews(terminations);
        truncationViews = createStepViews(truncations);
        doneViews = createStepViews(dones);
        valuePreResetViews = createStepViews(valuesPreReset);
        actionViews = createStepViews(actions);
        logprobViews = createStepViews(logprobs);
        learnerMaskViews = createStepViews(learnerMasks);
        valueViews = createStepViews(values);

        if (!args.featureFlags.contains(ExperimentConfig.FeatureFlag.MINIMAL_LOGGING)) {
            rotationStds = torch.zeros(new long[]{args.numSteps, args.numEnvs, Action.SIZE_LOOK_CHANGE}, deviceTensorOptions);
            actionEntropies = torch.zeros(new long[]{args.numSteps, args.numEnvs, Action.ACTION_SPACE_SIZE}, deviceTensorOptions);
            rotationStdViews = createStepViews(rotationStds);
            actionEntropyViews = createStepViews(actionEntropies);
        }

        nextTermination = torch.zeros(new long[]{args.numEnvs}, deviceTensorOptions);
        nextTruncation = torch.zeros(new long[]{args.numEnvs}, deviceTensorOptions);
        nextLstmState = new MinecraftRL.LSTMState(
            torch.zeros(new long[]{model.getLSTMLayers(), args.numEnvs, model.getLSTMHiddenSize()}, deviceTensorOptions),
            torch.zeros(new long[]{model.getLSTMLayers(), args.numEnvs, model.getLSTMHiddenSize()}, deviceTensorOptions));
        nextValuePreReset = torch.zeros(new long[]{args.numEnvs}, deviceTensorOptions);
        nextDone = torch.zeros(new long[]{args.numEnvs}, deviceTensorOptions);

        // Allocate some stuff ahead of time
        advantages = torch.zeros(new long[]{args.numSteps, args.numEnvs}, deviceTensorOptions);
        zerosLikeNumEnvs = torch.zeros(new long[]{args.numEnvs}, deviceTensorOptions).cuda();
        onesLikeNumEnvs = torch.ones(new long[]{args.numEnvs}, deviceTensorOptions).cuda();


        Debugger.mainDebugWindow.addControl(new VariableControl(Component.text(""), () -> logText));
        Debugger.mainDebugWindow.addControl(new VariableControl(Component.text("Env. Ready"), () -> environment.isReady()));
        Debugger.mainDebugWindow.addControl(new VariableControl(Component.text("Inner Loop"), () -> runningInnerLoop));
        Debugger.mainDebugWindow.addControl(new BooleanControl(Component.text("Run Training"), () -> runTraining, (value) -> runTraining = value));
        Debugger.mainDebugWindow.addControl(new ButtonControl(Component.text("Run Step"), () -> {
            runTraining = true;
            trainingStep();
            runTraining = false;
        }));
        Debugger.mainDebugWindow.addControl(new BooleanControl(Component.text("Sprint"), () -> sprint, (value) -> sprint = value));
        Debugger.mainDebugWindow.addControl(new VariableControl(Component.text("Iteration"), () -> iteration));
        Debugger.mainDebugWindow.addControl(new VariableControl(Component.text("Step"), () -> step));
        Debugger.mainDebugWindow.addControl(new VariableControl(Component.text("TPS"), () -> String.format("%.2f", Bukkit.getServer().getTPS()[0])));
        Debugger.mainDebugWindow.addText("");
        Debugger.mainDebugWindow.addText("Arguments:");
        // args
        Debugger.mainDebugWindow.addControl(new CounterControl(Component.text("Num Steps"), () -> args.numSteps, (value) -> args.numSteps = value));
        Debugger.mainDebugWindow.addControl(new CounterControl(Component.text("Num Iterations"), () -> args.numIterations, (value) -> args.numIterations = value));
        Debugger.mainDebugWindow.addControl(new VariableControl(Component.text("Num Envs"), () -> args.numEnvs));
        Debugger.mainDebugWindow.addControl(new VariableControl(Component.text("Batch Size"), () -> args.batchSize));
        Debugger.mainDebugWindow.addControl(new VariableControl(Component.text("Num Mini Batch"), () -> args.numMinibatches));

        CUDAAllocator allocator = torch_cuda.getAllocator();
        DeviceStats deviceStats = torch_cuda.getAllocator().getDeviceStats(device.index());

        System.out.println("torch.cuda_is_available() = " + torch.cuda_is_available());
        System.out.println("torch.cuda_device_count() = " + torch.cuda_device_count());
        System.out.println("torch.hasCUDA() = " + torch.hasCUDA());
        System.out.println("allocator.isHistoryEnabled() = " + allocator.isHistoryEnabled());
        System.out.println("deviceStats.allocation().allocated() = " + deviceStats.allocation().allocated());
        System.out.println("deviceStats.allocation().current() = " + deviceStats.allocation().current());
        System.out.println("deviceStats.allocation().freed() = " + deviceStats.allocation().freed());
        System.out.println("deviceStats.allocation().peak() = " + deviceStats.allocation().peak());
        System.out.println("deviceStats.allocated_bytes().allocated() = " + deviceStats.allocated_bytes().allocated());
        System.out.println("deviceStats.allocated_bytes().current() = " + deviceStats.allocated_bytes().current());
        System.out.println("deviceStats.allocated_bytes().freed() = " + deviceStats.allocated_bytes().freed());
        System.out.println("deviceStats.allocated_bytes().peak() = " + deviceStats.allocated_bytes().peak());
    }

    public static void shutdown() {
        closeStepViews(observationViews);
        observationViews = null;
        closeStepViews(serverObservationViews);
        serverObservationViews = null;
        closeStepViews(terminationViews);
        terminationViews = null;
        closeStepViews(truncationViews);
        truncationViews = null;
        closeStepViews(doneViews);
        doneViews = null;
        closeStepViews(valuePreResetViews);
        valuePreResetViews = null;
        closeStepViews(actionViews);
        actionViews = null;
        closeStepViews(logprobViews);
        logprobViews = null;
        closeStepViews(learnerMaskViews);
        learnerMaskViews = null;
        closeStepViews(valueViews);
        valueViews = null;
        if (historicalOpponents != null) {
            historicalOpponents.close();
            historicalOpponents = null;
        }
        if (learnerMasks != null) {
            learnerMasks.close();
            learnerMasks = null;
        }
        if (rotationStds != null) {
            rotationStds.close();
            rotationStds = null;
        }
        if (actionEntropies != null) {
            actionEntropies.close();
            actionEntropies = null;
        }
        if (leakLogger != null)
            leakLogger.close();
        if (trainingLogger != null)
            trainingLogger.close();
        if (nextDone != null) {
            nextDone.close();
            nextDone = null;
        }
        if (nextObs != null) {
            nextObs.close();
            nextObs = null;
        }
        if (nextServerObs != null) {
            nextServerObs.close();
            nextServerObs = null;
        }
        if (nextTermination != null) {
            nextTermination.close();
            nextTermination = null;
        }
        if (nextTruncation != null) {
            nextTruncation.close();
            nextTruncation = null;
        }
        if (nextValuePreReset != null) {
            nextValuePreReset.close();
            nextValuePreReset = null;
        }
        if (nextLstmState != null) {
            nextLstmState.close();
            nextLstmState = null;
        }
    }


    private static void initScalars(ExperimentConfig config) {
        closeScalars();
        SCALAR_GAMMA = new Scalar(config.gamma);
        SCALAR_GAMMA_GAE_LAMBDA = new Scalar(config.gamma * config.gaeLambda);
        SCALAR_NUM_ENVS = new Scalar(config.numEnvs);
        SCALAR_BATCH_SIZE = new Scalar(config.batchSize);
        SCALAR_CLIP_COEF = new Scalar(config.clipCoef);
        SCALAR_1_SUB_CLIP_COEF = new ScalarOptional(new Scalar(1.0 - config.clipCoef));
        SCALAR_1_ADD_CLIP_COEF = new ScalarOptional(new Scalar(1.0 + config.clipCoef));
        SCALAR_NEG_CLIP_COEF = new ScalarOptional(new Scalar(-config.clipCoef));
        SCALAR_OPT_CLIP_COEF = new ScalarOptional(new Scalar(config.clipCoef));
        SCALAR_ENT_COEF = new Scalar(config.entCoef);
        SCALAR_VF_COEF = new Scalar(config.vfCoef);
        scalarsInitialized = true;
    }

    private static void closeScalars() {
        SCALAR_GAMMA.close();
        SCALAR_GAMMA_GAE_LAMBDA.close();
        SCALAR_NUM_ENVS.close();
        SCALAR_BATCH_SIZE.close();
        SCALAR_CLIP_COEF.close();
        SCALAR_1_SUB_CLIP_COEF.close();
        SCALAR_1_ADD_CLIP_COEF.close();
        SCALAR_NEG_CLIP_COEF.close();
        SCALAR_OPT_CLIP_COEF.close();
        SCALAR_ENT_COEF.close();
        SCALAR_VF_COEF.close();
        scalarsInitialized = false;
    }

    private static Tensor[] createStepViews(Tensor buffer) {
        Tensor[] views = new Tensor[Math.toIntExact(buffer.size(0))];
        for (int i = 0; i < views.length; i++) {
            views[i] = buffer.get(i);
            views[i].retainReference();
        }
        return views;
    }

    private static void closeStepViews(Tensor[] views) {
        if (views != null) {
            for (Tensor view : views) {
                view.close();
            }
        }
    }

    public static void trainingStep() {
        if (CURRENT_MODE != MachineLearningPlayer.Mode.TRAINING) return;
        if (!runTraining) return;

        if (!environment.isReady()) {
            Bukkit.broadcast(Component.text("Environment is not ready for training."));
            LOGGER.warn("Attempted to run training step, but environment is not ready.");
            runTraining = false;
            return;
        }

        if (resetResult == null) {
            LOGGER.info("Initial environment reset...");
            resetResult = environment.reset();
            for (int pair = 0; pair < args.numEnvs / 2; pair++) {
                historicalOpponents.resetPair(pair);
            }
            Tensor tensor = resetResult.observationsTensor();
            nextObs = tensor.to(device, torch.ScalarType.Float);
            tensor.close();
            Tensor soTensor = resetResult.serverObservationsTensor();
            nextServerObs = soTensor.to(device, torch.ScalarType.Float);
            soTensor.close();
        }

        if (sprint) {
            Bukkit.getServerTickManager().requestGameToSprint(200);
        } else {
            Bukkit.getServerTickManager().stopSprinting();
        }

        // TODO: do observations every 2 ticks instead of every tick

        try {

            if (!runningInnerLoop) {
                epochSetup();
                if (!runTraining) return;
            }

            runPostTickStep();

            if (step >= args.numSteps) {
                step = 0;
                runningInnerLoop = false;
                finishEpoch();
                return;
            }

            runPreTickStep();
        } catch (Exception e) {
            LOGGER.error("Exception during training step at iteration {}, step {}: {}", iteration, step, e.getMessage());
            e.printStackTrace();
            runTraining = false;
            if (!quitOnFinish) {
                LOGGER.error("Training has been paused at iteration {}, step {}. Use /ml run to resume, or restart the server.", iteration, step);
                return;
            }
            LOGGER.error("Training aborted at iteration {}, step {} ({}: {}). This was a headless run, so the server is shutting.",
                iteration, step, e.getClass().getSimpleName(), e.getMessage(), e);
            shutdown();
            Bukkit.getServer().shutdown();
        }
    }


    public static void onFatalSetupError(Throwable t) {
        LOGGER.error("Training setup failed ({}: {}).", t.getClass().getSimpleName(), t.getMessage(), t);
        shutdown();
        if (quitOnFinish) {
            Bukkit.getServer().shutdown();
        } else {
            LOGGER.error("Training never started. Fix the problem above and restart the server.");
        }
    }


    public static void epochSetup() {
        if (Debugger.isEnabled()) logText = "Epoch Setup...";
        if (!scalarsInitialized) {
            throw new IllegalStateException(
                "TrainingManager precomputed scalars are not initialized. setup() must be called with the ExperimentConfig that will actually be used before any training step runs.");
        }

        iterationStartTime = System.currentTimeMillis();

        if (iteration >= args.numIterations + 1) {
            LOGGER.info("Maximum iterations reached. Stopping training.");
            runTraining = false;
            leakLogger.close();
            if (quitOnFinish) Bukkit.getServer().shutdown();
            return;
        }

        leakLogger.iterStart(iteration);
        curriculum.update();
        logMap.put("curriculum_bow_usage", curriculum.bowUsage());
        logMap.put("curriculum_bow_bonus", (double) curriculum.holdingBonus(1) * args.rewards.slotCurriculum());
        logMap.put("curriculum_sword_bonus", (double) curriculum.holdingBonus(0) * args.rewards.slotCurriculum());
        logMap.put("curriculum_distance_factor", (double) Curriculum.proximityFade(iteration));

        // Reset iteration stats
        numTerminations = 0;
        numTruncations = 0;
        accumulatedStatistics = new LoggedStatistics();
        /*
        initial_lstm_state = (next_lstm_state[0].clone(), next_lstm_state[1].clone())
         */
        if (initialLSTMState != null) {
            initialLSTMState.close();
        }
        initialLSTMState = nextLstmState.clone();

        /*
        if args.anneal_lr:
            frac = 1.0 - (iteration - 1.0) / args.num_iterations
            lrnow = frac * args.learning_rate
            optimizer.param_groups[0]["lr"] = lrnow
         */
        if (args.annealLr) {
            double frac = 1.0 - (iteration - 1.0) / args.numIterations;
            double lrNow = frac * args.learningRate;
            OptimizerOptions options = optimizer.param_groups().get(0).options();
            options.set_lr(lrNow);
            options.close();
        }
    }

    public static void runPreTickStep() {
        PointerScope scope = new PointerScope();
        if (Debugger.isEnabled()) logText = "Run Steps...";
        leakLogger.stepStart(iteration);

        /*
        for step in range(0, args.num_steps):
         */
        runningInnerLoop = true;

        /*
        global_step += args.num_envs
        obs[step] = next_obs
        dones[step] = next_done
         */

        // globalStep += args.numEnvs;

        try (Tensor detached = nextObs.detach()) {
            observationViews[step].copy_(detached);
        }
        try (Tensor detached = nextServerObs.detach()) {
            serverObservationViews[step].copy_(detached);
        }
        terminationViews[step].copy_(nextTermination);
        truncationViews[step].copy_(nextTruncation);
        doneViews[step].copy_(nextDone);
        if (nextValuePreReset != null) valuePreResetViews[step].copy_(nextValuePreReset);

        /*
        with torch.no_grad():
            action, logprob, _, value, next_lstm_state = agent.get_action_and_value(
                next_obs, next_lstm_state, next_done
            )
            values[step] = value.flatten()
         */
        if (Debugger.isEnabled()) logText = "Getting action and value for step " + step;

        // with torch.no_grad():
        NoGradGuard noGrad = new NoGradGuard();
        Tensor rotationStdStep = rotationStdViews == null ? null : rotationStdViews[step];
        Tensor actionEntropyStep = actionEntropyViews == null ? null : actionEntropyViews[step];
        MinecraftRL.ActionAndValue actionResult = model.getActionAndValue(nextObs, nextServerObs, nextLstmState, nextDone, null, rotationStdStep, actionEntropyStep);
        historicalOpponents.apply(nextObs, nextServerObs, nextLstmState, nextDone, actionResult);
        int[] learnerMask = historicalOpponents.learnerMask();
        try (Tensor mask = torch.tensor(learnerMask)) {
            learnerMaskViews[step].copy_(mask);
        }
        nextLstmState.copy_(actionResult.lstmState());

        try (
            Tensor value = actionResult.value();
            Tensor flattened = value.flatten(); // (numEnvs, 1) -> (numEnvs,)
        ) {
            valueViews[step].copy_(flattened);
        }

        noGrad.close();

        /*
        actions[step] = action
        logprobs[step] = logprob
         */

        Tensor actionResultAction = actionResult.action();
        try (Tensor detachedAction = actionResultAction.detach();) {
            actionViews[step].copy_(detachedAction);
        }
        logprobViews[step].copy_(actionResult.totalLogProbs());


        if (Debugger.isEnabled()) logText = "Stepping environment for step " + step;
        /*
        next_obs, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())
         */

        float[] actionArray = new float[args.numEnvs * Action.ACTION_SPACE_SIZE];
        actionResultAction.cpu().data_ptr_float().get(actionArray);
        actionResultAction.close();
        for (int i = 0; i < args.numEnvs; i++) {
            if (learnerMask[i] != 0) {
                curriculum.recordSlot((int) actionArray[i * Action.ACTION_SPACE_SIZE + Action.OFFSET_SLOT_CHANGE]);
            }
        }
        environment.preTickStep(actionArray);

        actionResult.close();

        needsPostTickStep = true;
        scope.close();
    }

    ///  A server tick happens between these functions

    public static void runPostTickStep() {
        if (!needsPostTickStep) {
            LOGGER.warn("runPostTickStep called without a preTickStep. Skipping step.");
            return;
        }

        PointerScope scope = new PointerScope();

        /*
        next_obs, reward, terminations, truncations, infos = envs.step(action.cpu().numpy())
        next_done = np.logical_or(terminations, truncations)
        rewards[step] = torch.tensor(reward).to(device).view(-1)
        next_obs, next_done = torch.Tensor(next_obs).to(device), torch.Tensor(next_done).to(device)
         */
        VectorStepResult stepResult = environment.postTickStep(model, nextLstmState, device);
        for (int i = 0; i < args.numEnvs; i += 2) {
            if (stepResult.terminated()[i] || stepResult.truncated()[i]) {
                historicalOpponents.applyResult(i / 2, stepResult.outcomes()[i]);
            }
        }

        try (Tensor rawObs = stepResult.observationsTensor()) {
            nextObs.copy_(rawObs);
        }
        try (Tensor rawServerObs = stepResult.serverObservationsTensor()) {
            nextServerObs.copy_(rawServerObs);
        }

        TensorOptions tensorOptions = new TensorOptions().device(new DeviceOptional(device)).dtype(new ScalarTypeOptional(torch.ScalarType.Float));

        nextTermination.copy_(torch.tensor(stepResult.terminatedInt(), tensorOptions));
        nextTruncation.copy_(torch.tensor(stepResult.truncatedInt(), tensorOptions));
        nextDone.copy_(torch.tensor(stepResult.logicalOrTerminationsAndTruncations(), tensorOptions));

        Tensor stepRewards = torch.tensor(stepResult.rewards(), tensorOptions); // (numEnvs,)
        try (Tensor rewardSlice = rewards.get(step)) {
            rewardSlice.copy_(stepRewards);
        }
        stepRewards.close();

        if (nextValuePreReset != null) nextValuePreReset.close();
        nextValuePreReset = stepResult.nextValuePreReset();
        if (nextValuePreReset != null) nextValuePreReset.retainReference();

        numTerminations += stepResult.numTerminations();
        numTruncations += stepResult.numTruncations();

        logMap.put("num_terminations", numTerminations);
        logMap.put("num_truncations", numTruncations);

        accumulatedStatistics.add(stepResult.stats());

        logMap.put("bow_selected_steps", accumulatedStatistics.bowSelectedSteps());
        logMap.put("bow_drawing_steps", accumulatedStatistics.bowDrawingSteps());
        logMap.put("bow_fully_drawn_steps", accumulatedStatistics.bowFullyDrawnSteps());
        logMap.put("shield_using_steps", accumulatedStatistics.shieldUsingSteps());
        logMap.put("damage_dealt", accumulatedStatistics.damageDealt());
        logMap.put("damage_taken", accumulatedStatistics.damageTaken());
        logMap.put("damage_blocked", accumulatedStatistics.damageBlocked());
        logMap.put("arrows_fired", accumulatedStatistics.arrowsFired());
        logMap.put("arrows_hit", accumulatedStatistics.arrowsHit());
        logMap.put("avg_hp_diff_on_terminate", accumulatedStatistics.avgHpDiffOnTerminate());
        logMap.put("avg_distance_between", accumulatedStatistics.avgDistanceBetween());

        scope.close();

        step++;
    }

    public static void finishEpoch() {
        if (Debugger.isEnabled()) logText = "Finish Epoch...";

        PointerScope scope = new PointerScope();
        leakLogger.collectionEnd(iteration);

        /*
        with torch.no_grad():
         */
        AutogradState.get_tls_state().set_grad_mode(false); // with torch.no_grad():

        /*
        next_value = agent.get_value(
            next_obs,
            next_lstm_state,
            next_done,
        ).reshape(1, -1)
        advantages = torch.zeros_like(rewards).to(device)
         */

        Tensor nextValueRaw = model.getValue(nextObs, nextServerObs, nextLstmState, nextDone);
        Tensor nextValue = nextValueRaw.reshape(-1); // (numEnvs, 1) -> (numEnvs,)
        nextValueRaw.close();
        advantages.zero_();

        /*
        lastgaelam = 0
        for t in reversed(range(args.num_steps)):
            if t == args.num_steps - 1:
                nextnonterminal = 1.0 - next_done
                nextvalues = next_value
            else:
                nextnonterminal = 1.0 - dones[t + 1]
                nextvalues = values[t + 1]
            delta = rewards[t] + args.gamma * nextvalues * nextnonterminal - values[t]
            advantages[t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
         */

        Tensor lastGAELam = torch.zeros(new long[]{args.numEnvs}, new TensorOptions(device));

        // TODO: Test whether pulling to the .cpu() and running java math is faster than doing it in torch

        for (int t = args.numSteps - 1; t >= 0; t--) {
            PointerScope loopScope = new PointerScope();

            Tensor terminated;
            Tensor truncated;
            Tensor valueTrunc;
            Tensor valueNormal;
            if (t == args.numSteps - 1) {
                terminated = nextTermination;
                truncated = nextTruncation;
                valueTrunc = nextValuePreReset == null ? zerosLikeNumEnvs : nextValuePreReset;
                valueNormal = nextValue;
            } else {
                terminated = terminations.get(t + 1);
                truncated = truncations.get(t + 1);
                valueTrunc = valuesPreReset.get(t + 1);
                valueNormal = values.get(t + 1);
            }

            Tensor nextNonTerminal = onesLikeNumEnvs.sub(terminated);
            Tensor condition = truncated.eq(SCALAR_ONE);
            Tensor nextValues = torch.where(condition, valueTrunc, valueNormal).mul(nextNonTerminal);

            Tensor mul1 = nextValues.mul(SCALAR_GAMMA);
            Tensor add1 = rewards.get(t).add(mul1);
            Tensor delta = add1.sub(values.get(t));

            Tensor traceContinuation;
            try (Tensor ones = torch.ones_like(truncated);
                 Tensor notTruncated = ones.sub(truncated)) {
                traceContinuation = nextNonTerminal.mul(notTruncated);
            }
            Tensor mul22 = traceContinuation.mul(SCALAR_GAMMA_GAE_LAMBDA);
            Tensor mul2 = mul22.mul(lastGAELam);
            Tensor advantage = delta.add(mul2);

            advantages.get(t).copy_(advantage);
            lastGAELam.copy_(advantage);

            mul1.close();
            add1.close();
            delta.close();
            mul22.close();
            traceContinuation.close();
            mul2.close();
            advantage.close();
            nextNonTerminal.close();
            nextValues.close();
            if (t != args.numSteps - 1) {
                terminated.close();
                truncated.close();
                valueTrunc.close();
                valueNormal.close();
            }

            loopScope.close();
        }
        nextValue.close();

        /*
        returns = advantages + values
         */

        Tensor returns = advantages.add(values);

        AutogradState.get_tls_state().set_grad_mode(true);

        /*
        # flatten the batch
        b_obs = obs.reshape((-1,) + envs.single_observation_space.shape)
        b_logprobs = logprobs.reshape(-1)
        b_actions = actions.reshape((-1,) + envs.single_action_space.shape)
        b_dones = dones.reshape(-1)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)
        b_values = values.reshape(-1)
         */

        /// [numSteps*numEnvs, obs_space]
        Tensor bObs = observations.reshape(-1, Observation.OBSERVATION_SPACE_SIZE); // (numSteps, numEnvs, OBSERVATION_SPACE_SIZE) -> (numSteps*numEnvs, OBSERVATION_SPACE_SIZE)
        /// [numSteps*numEnvs, server_obs_space]
        Tensor bServerObs = serverObservations.reshape(-1, ServerObservation.SERVER_OBSERVATION_SPACE_SIZE); // (numSteps, numEnvs, OBSERVATION_SPACE_SIZE) -> (numSteps*numEnvs, OBSERVATION_SPACE_SIZE)
        /// [numSteps*numEnvs]
        Tensor bLogProbs = logprobs.reshape(-1); // (numSteps, numEnvs) -> (numSteps*numEnvs,)
        /// [numSteps*numEnvs, action_space]
        Tensor bActions = actions.reshape(-1, Action.ACTION_SPACE_SIZE); // (numSteps, numEnvs, ACTION_SPACE_SIZE) -> (numSteps*numEnvs, ACTION_SPACE_SIZE)
        /// [numSteps*numEnvs]
        Tensor bDones = dones.reshape(-1); // (numSteps, numEnvs) -> (numSteps*numEnvs,)
        /// [numSteps*numEnvs]
        Tensor bAdvantages = advantages.reshape(-1); // (numSteps, numEnvs) -> (numSteps*numEnvs,)
        /// [numSteps*numEnvs]
        Tensor bReturns = returns.reshape(-1); // (numSteps, numEnvs) -> (numSteps*numEnvs,)
        /// [numSteps*numEnvs]
        Tensor bValues = values.reshape(-1); // (numSteps, numEnvs) -> (numSteps*numEnvs,)
        /// [numSteps*numEnvs]
        Tensor bLearnerMasks = learnerMasks.reshape(-1); // (numSteps, numEnvs) -> (numSteps*numEnvs,)


        /*
        assert args.num_envs % args.num_minibatches == 0
        */

        if (args.numEnvs % args.numMinibatches != 0) {
            throw new IllegalStateException("numEnvs must be divisible by numMinibatches");
        }
        int envsPerBatch = args.numEnvs / args.numMinibatches;
        Tensor envinds = torch.arange(SCALAR_NUM_ENVS, new TensorOptions(device));
        envinds.retainReference();
        Tensor flatinds = torch.arange(SCALAR_BATCH_SIZE, new TensorOptions(device)).reshape(args.numSteps, args.numEnvs); // (numSteps*numEnvs,) -> (numSteps, numEnvs)

        leakLogger.afterGae(iteration);


        if (args.featureFlags.contains(ExperimentConfig.FeatureFlag.DEBUG_REPEATABILITY_TEST)) {
            try (NoGradGuard guard = new NoGradGuard()) {
                // Run back the recorded trajectories to see if they match
                // Measuring maximum absolute log-probability difference, maximum absolute value-prediction difference

                MinecraftRL.LSTMState lstmState = initialLSTMState.clone();

                Tensor valueDiffs = torch.ones(args.numSteps).neg_();
                Tensor logProbDiffs = torch.ones(args.numSteps).neg_();

                for (int step = 0; step < args.numSteps; step++) {
                    Tensor observation = observationViews[step];
                    Tensor serverObservation = serverObservationViews[step];
                    Tensor done = doneViews[step];
                    Tensor action = actionViews[step];
                    Tensor expectedValue = valueViews[step];
                    Tensor expectedLogProbs = logprobViews[step];
                    Tensor learnerMask = learnerMaskViews[step];

                    MinecraftRL.ActionAndValue actionResult = model.getActionAndValue(observation, serverObservation, lstmState, done, action);
                    lstmState.close();
                    lstmState = actionResult.lstmState();

                    try (Tensor value = actionResult.value().view(-1);
                         Tensor diff = value.sub(expectedValue);
                         Tensor abs = diff.abs();
                         Tensor masked = abs.mul(learnerMask);
                         Tensor valueDifference = masked.max()
                    ) {
                        valueDiffs.get(step).copy_(valueDifference);
                    }

                    try (Tensor logProbs = actionResult.totalLogProbs();
                         Tensor diff = logProbs.sub(expectedLogProbs);
                         Tensor abs = diff.abs();
                         Tensor masked = abs.mul(learnerMask);
                         Tensor logProbDifference = masked.max()
                    ) {
                        logProbDiffs.get(step).copy_(logProbDifference);
                    }
                }

                LOGGER.info("DEBUG ! Model repeat prediction results:");
                LOGGER.info("Maximum absolute value differences {}", tensorString(valueDiffs));
                LOGGER.info("Maximum absolute log-probability differences {}", tensorString(logProbDiffs));
                LOGGER.info("Learner rows {}", tensorString(learnerMasks.sum()));
            }
        }

        /*
        clipfracs = []
        for epoch in range(args.update_epochs):
            */

        int epochsCompleted = 0;
        for (int epoch = 0; epoch < args.updateEpochs; epoch++) {
            PointerScope epochScope = new PointerScope();

            int learnerRowTotal = 0;
            Tensor approxKLTotal = torch.zeros(new long[]{1}, new TensorOptions(device));
            Tensor oldApproxKLTotal = torch.zeros(new long[]{1}, new TensorOptions(device));
            Tensor vLossTotal = torch.zeros(new long[]{1}, new TensorOptions(device));
            Tensor pgLossTotal = torch.zeros(new long[]{1}, new TensorOptions(device));
            Tensor entropyLossTotal = torch.zeros(new long[]{1}, new TensorOptions(device));
            Tensor clipFracTotal = torch.zeros(new long[]{1}, new TensorOptions(device));

            /*
            np.random.shuffle(envinds)
             */
            Tensor randperm = torch.randperm(args.numEnvs, new TensorOptions(device));
            Tensor oldEnvIds = envinds;
            envinds = envinds.index_select(0, randperm); // (args.numEnvs,) -> (args.numEnvs,)
            envinds.retainReference();
            oldEnvIds.close();
            randperm.close();

            /*
            for start in range(0, args.num_envs, envsperbatch):
             */

            for (int start = 0; start < args.numEnvs; start += envsPerBatch) {
                PointerScope batchScope = new PointerScope();
                /*
                end = start + envsperbatch
                mbenvinds = envinds[start:end]
                mb_inds = flatinds[:, mbenvinds].ravel()  # be really careful about the index
                */

                Tensor mbenvinds = envinds.narrow(0, start, envsPerBatch); // (numEnvs,) -> (envsPerBatch,)
                Tensor flatindsindexselect = flatinds.index_select(1, mbenvinds);
                Tensor mb_inds = flatindsindexselect.ravel(); // (numSteps, numEnvs) -> (numSteps, envsPerBatch) -> (numSteps*envsPerBatch,)
                flatindsindexselect.close();

                Tensor learnerRows;
                try (Tensor mask = bLearnerMasks.index_select(0, mb_inds);
                     Tensor nonzero = mask.nonzero()) {
                    learnerRows = nonzero.reshape(-1);
                }

                if (learnerRows.numel() == 0) {
                    batchScope.close();
                    continue;
                }

                int learnerRowCount = Math.toIntExact(learnerRows.numel());

                /*
                _, newlogprob, entropy, newvalue, _ = agent.get_action_and_value(
                    b_obs[mb_inds],
                    (initial_lstm_state[0][:, mbenvinds], initial_lstm_state[1][:, mbenvinds]),
                    b_dones[mb_inds],
                    b_actions[mb_inds],
                )
                 */

                Tensor lstmStateHidden = initialLSTMState.hiddenState().index_select(1, mbenvinds); // (1, numEnvs, hidden_size) -> (1, envsPerBatch, hidden_size)
                Tensor lstmStateCell = initialLSTMState.cellState().index_select(1, mbenvinds); // (1, numEnvs, hidden_size) -> (1, envsPerBatch, hidden_size)

                Tensor mbObs = bObs.index_select(0, mb_inds);
                Tensor mbServerObs = bServerObs.index_select(0, mb_inds);
                Tensor mbDones = bDones.index_select(0, mb_inds);
                Tensor mbActions = bActions.index_select(0, mb_inds);

                MinecraftRL.ActionAndValue actionAndValueResult = model.getActionAndValue(
                    mbObs, // (numSteps*numEnvs, OBSERVATION_SPACE_SIZE) -> (batchSize, OBSERVATION_SPACE_SIZE)
                    mbServerObs, // (numSteps*numEnvs, SERVER_OBSERVATION_SPACE_SIZE) -> (batchSize, SERVER_OBSERVATION_SPACE_SIZE)
                    new MinecraftRL.LSTMState(lstmStateHidden, lstmStateCell),
                    mbDones, // (numSteps*numEnvs,) -> (batchSize,)
                    mbActions // (numSteps*numEnvs, ACTION_SPACE_SIZE) -> (batchSize, ACTION_SPACE_SIZE)
                );
                lstmStateHidden.close();
                lstmStateCell.close();

                /*
                logratio = newlogprob - b_logprobs[mb_inds]
                ratio = logratio.exp()
                */

                Tensor totalLogProbs = actionAndValueResult.totalLogProbs().index_select(0, learnerRows);
                Tensor learnerIndices = mb_inds.index_select(0, learnerRows);
                mb_inds.close();
                mb_inds = learnerIndices;
                Tensor selected = bLogProbs.index_select(0, mb_inds); // (numSteps*numEnvs,) -> (batchSize,)
                Tensor logRatio = totalLogProbs.sub(selected);
                Tensor ratio = logRatio.exp();

                totalLogProbs.close();
                selected.close();

                /*
                with torch.no_grad():
                    # calculate approx_kl http://joschu.net/blog/kl-approx.html
                    old_approx_kl = (-logratio).mean()
                    approx_kl = ((ratio - 1) - logratio).mean()
                    clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]
                 */

                AutogradState.get_tls_state().set_grad_mode(false); // with torch.no_grad():

                Tensor oldApproxKlTensor = logRatio.neg().mean();
                Tensor ratioSub = ratio.sub(SCALAR_ONE);
                Tensor subLogRa = ratioSub.sub(logRatio);
                Tensor approxKlTensor = subLogRa.mean();
                Tensor subAbs = ratioSub.abs();
                Tensor subAbsGT = subAbs.gt(SCALAR_CLIP_COEF);
                Tensor toFloat = subAbsGT.to(torch.ScalarType.Float);
                Tensor floatMean = toFloat.mean();

                try (Scalar count = new Scalar(learnerRowCount)) {
                    oldApproxKLTotal.add_(oldApproxKlTensor.mul_(count));
                    approxKLTotal.add_(approxKlTensor.mul_(count));
                }

                approxKlTensor.close();
                oldApproxKlTensor.close();

                ratioSub.close();
                subLogRa.close();
                subAbs.close();
                subAbsGT.close();
                toFloat.close();

                AutogradState.get_tls_state().set_grad_mode(true);

                /*
                mb_advantages = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)
                 */

                Tensor mbAdvantages = bAdvantages.index_select(0, mb_inds); // (numSteps*numEnvs,) -> (batchSize,)

                if (args.normAdv) {
                    Tensor mean = mbAdvantages.mean();
                    Tensor std = mbAdvantages.std(false);
                    Tensor shiftedAdvantages = mbAdvantages.sub(mean);
                    Tensor stdWithEps = std.add(SCALAR_1E_8);
                    Tensor normalizedAdvantages = shiftedAdvantages.div(stdWithEps);
                    mbAdvantages.close();
                    mean.close();
                    std.close();
                    shiftedAdvantages.close();
                    stdWithEps.close();
                    mbAdvantages = normalizedAdvantages;
                }

                /*
                # Policy loss
                pg_loss1 = -mb_advantages * ratio
                pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                */


                Tensor pgLoss1 = mbAdvantages.neg().mul(ratio);
                Tensor pgLoss2 = mbAdvantages.neg().mul(
                    torch.clamp(ratio, SCALAR_1_SUB_CLIP_COEF, SCALAR_1_ADD_CLIP_COEF)
                );
                Tensor pgLoss = torch.max(pgLoss1, pgLoss2).mean();

                /*
                newvalue = newvalue.view(-1)
                */

                Tensor newvalue = actionAndValueResult.value().view(-1).index_select(0, learnerRows); // (batch, 1) -> (batch,)

                /*
                if args.clip_vloss:
                 */
                Tensor bReturnsMbInds = bReturns.index_select(0, mb_inds); // (numSteps*numEnvs,) -> (batchSize,)
                Tensor bValueMbInds = bValues.index_select(0, mb_inds); // (numSteps*numEnvs,) -> (batchSize,)

                Tensor vLoss;
                if (args.clipVloss) {
                    /*
                    v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        newvalue - b_values[mb_inds],
                        -args.clip_coef,
                        args.clip_coef,
                    )
                    v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                    v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                    v_loss = 0.5 * v_loss_max.mean()
                     */

                    Tensor vLossUnclipped = newvalue.sub(bReturnsMbInds).square();

                    Tensor vClipped = bValueMbInds.add(
                        torch.clamp(
                            newvalue.sub(bValueMbInds),
                            SCALAR_NEG_CLIP_COEF,
                            SCALAR_OPT_CLIP_COEF
                        )
                    );

                    Tensor vLossClipped = vClipped.sub(bReturnsMbInds).square();
                    Tensor vLossMax = torch.max(vLossUnclipped, vLossClipped);
                    vLoss = vLossMax.mean().mul(SCALAR_0_5);
                    vLossUnclipped.close();
                    vClipped.close();
                    vLossClipped.close();
                    vLossMax.close();
                } else {
                    /*
                    else:
                        v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()
                     */
                    vLoss = newvalue.sub(bReturnsMbInds).square().mean().mul(SCALAR_0_5);
                }

                /*
                entropy_loss = entropy.mean()
                loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef
                */

                Tensor entropyLoss = actionAndValueResult.totalEntropy().index_select(0, learnerRows).mean();
                Tensor loss = pgLoss.sub(
                    entropyLoss.mul(SCALAR_ENT_COEF)
                ).add(
                    vLoss.mul(SCALAR_VF_COEF)
                );

                /*
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
                optimizer.step()
                */

                optimizer.zero_grad();
                loss.backward();
                torch.clip_grad_norm_(modelParameters, args.maxGradNorm);
                optimizer.step();

                try (NoGradGuard ignored = new NoGradGuard(); Scalar count = new Scalar(learnerRowCount);
                     Tensor weightedClip = floatMean.detach().mul(count);
                     Tensor weightedPolicy = pgLoss.detach().mul(count);
                     Tensor weightedEntropy = entropyLoss.detach().mul(count);
                     Tensor weightedValue = vLoss.detach().mul(count)) {
                    clipFracTotal.add_(weightedClip);
                    pgLossTotal.add_(weightedPolicy);
                    entropyLossTotal.add_(weightedEntropy);
                    vLossTotal.add_(weightedValue);
                }

                floatMean.close();
                actionAndValueResult.close();
                mbenvinds.close();
                mb_inds.close();
                mbAdvantages.close();
                logRatio.close();
                ratio.close();
                pgLoss1.close();
                pgLoss2.close();
                pgLoss.close();
                newvalue.close();
                bReturnsMbInds.close();
                bValueMbInds.close();
                entropyLoss.close();
                vLoss.close();
                loss.close();

                learnerRowTotal += learnerRowCount;

                batchScope.close();
            }


            /*
            if args.target_kl is not None and approx_kl > args.target_kl:
                break
             */

            if (learnerRowTotal == 0) {
                epochScope.close();
                throw new IllegalStateException("PPO epoch contains no learner rows");
            }
            Scalar totalKLScalar = approxKLTotal.item();
            double avgApproxKl = totalKLScalar.toDouble() / learnerRowTotal;
            logMap.put("approx_kl", avgApproxKl);
            totalKLScalar.close();

            if (!args.featureFlags.contains(ExperimentConfig.FeatureFlag.MINIMAL_LOGGING)) {
                Scalar totalOldKLScalar = oldApproxKLTotal.item();
                Scalar totalVLossScalar = vLossTotal.item();
                Scalar totalPgLossScalar = pgLossTotal.item();
                Scalar totalEntropyLossScalar = entropyLossTotal.item();
                Scalar clipFracScalar = clipFracTotal.item();

                double avgOldApproxKl = totalOldKLScalar.toDouble() / learnerRowTotal;
                double avgVLoss = totalVLossScalar.toDouble() / learnerRowTotal;
                double avgPgLoss = totalPgLossScalar.toDouble() / learnerRowTotal;
                double avgEntropyLoss = totalEntropyLossScalar.toDouble() / learnerRowTotal;
                double clipFrac = clipFracScalar.toDouble() / learnerRowTotal;

                logMap.put("old_approx_kl", avgOldApproxKl);
                logMap.put("value_loss", avgVLoss);
                logMap.put("policy_loss", avgPgLoss);
                logMap.put("entropy_loss", avgEntropyLoss);
                logMap.put("clip_fraction", clipFrac);

                totalOldKLScalar.close();
                totalVLossScalar.close();
                totalPgLossScalar.close();
                totalEntropyLossScalar.close();
                clipFracScalar.close();
            }


            epochScope.close();

            epochsCompleted++;
            if (args.targetKl != null && avgApproxKl > args.targetKl) {
                LOGGER.warn("Target KL ({}) exceeded ({}). Breaking from update epochs.", args.targetKl, avgApproxKl);
                break;
            }

        }

        logMap.put("epochs_completed", epochsCompleted);

        LOGGER.info("==================== Finished Epoch for Iteration:   {}, Pointers:   {} ====================", iteration, Pointer.totalCount());

        if (!args.featureFlags.contains(ExperimentConfig.FeatureFlag.MINIMAL_LOGGING)) {

            leakLogger.afterEpochs(iteration);
            leakLogger.snapshotDump(iteration);

            /*
            y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
            var_y = np.var(y_true)
            explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y
             */

            Tensor learnerIndices = bLearnerMasks.nonzero().reshape(-1);


            Tensor rows = rotationStds.reshape(-1, Action.SIZE_LOOK_CHANGE).index_select(0, learnerIndices).cpu();
            Tensor quantiles = torch.quantile(rows, torch.tensor(0.05f, 0.5f, 0.95f),
                new LongOptional(0), false, "linear").mul(new Scalar(Action.ROTATION_DEGREES_PER_UNIT));
            for (int axis = 0; axis < 2; axis++) {
                String prefix = axis == 0 ? "yaw_std_deg_" : "pitch_std_deg_";
                logMap.put(prefix + "p05", quantiles.get(0).get(axis).item().toDouble());
                logMap.put(prefix + "p50", quantiles.get(1).get(axis).item().toDouble());
                logMap.put(prefix + "p95", quantiles.get(2).get(axis).item().toDouble());
            }

            Tensor means = actionEntropies.reshape(-1, Action.ACTION_SPACE_SIZE)
                .index_select(0, learnerIndices).mean(0).cpu();
            String[] columns = {
                "entropy_forward", "entropy_strafe", "entropy_sprint_sneak", "entropy_attack_use",
                "entropy_jump", "entropy_slot", "entropy_yaw", "entropy_pitch"
            };
            for (int i = 0; i < columns.length; i++) {
                double entropy = means.get(i).item().toDouble();
                logMap.put(columns[i], entropy);
                if (i < Action.OFFSET_LOOK_CHANGE) {
                    int choices = i < Action.OFFSET_JUMPING ? 3 : 2;
                    logMap.put(columns[i] + "_normalized", entropy / Math.log(choices));
                }
            }

            Tensor yPred = bValues.index_select(0, learnerIndices).cpu();
            Tensor yTrue = bReturns.index_select(0, learnerIndices).cpu();
            double varY = yTrue.var().item().toDouble();
            double explainedVar;
            if (varY == 0) {
                explainedVar = Double.NaN;
            } else {
                Scalar scalar = new Scalar(varY);
                Tensor sub = yTrue.sub(yPred);
                Tensor var = sub.var();
                Tensor div = var.div(scalar);
                Scalar item = div.item();
                explainedVar = 1.0 - item.toDouble();

                scalar.close();
                sub.close();
                var.close();
                div.close();
                item.close();
            }
            logMap.put("explained_variance", explainedVar);

            try (PointerScope scopeLogger = new PointerScope()) {
                OptimizerOptions options = optimizer.param_groups().get(0).options();
                logMap.put("learning_rate", options.get_lr());
                options.close();

                double iterationTime = ((System.currentTimeMillis() - iterationStartTime) / 1000.0);
                double sps = ((args.numSteps) / iterationTime);
                double averageRewards = rewards.mean().item().toDouble();
                double totalRewards = rewards.sum().item().toDouble();
                logMap.put("iteration_time", iterationTime);
                logMap.put("steps_per_second", sps);
                logMap.put("average_rewards", averageRewards);
                logMap.put("total_rewards", totalRewards);

                DeviceStats torchStats = torch_cuda.getAllocator().getDeviceStats(device.index());
                Stat allocatedBytes = torchStats.allocated_bytes();
                Stat reservedBytes = torchStats.reserved_bytes();
                Stat activeBytes = torchStats.active_bytes();
                long heapUsed = Runtime.getRuntime().totalMemory() - Runtime.getRuntime().freeMemory();

                logMap.put("torch_allocated_bytes_current", allocatedBytes.current());
                logMap.put("torch_reserved_bytes_current", reservedBytes.current());
                logMap.put("torch_active_bytes_current", activeBytes.current());
                // The native working-set scan can stall the server thread for tens of seconds.
                if (!args.featureFlags.contains(ExperimentConfig.FeatureFlag.SKIP_PHYSICAL_BYTES)) {
                    logMap.put("javacpp_physical_bytes", Pointer.physicalBytes());
                }
                logMap.put("javacpp_pointer_count", Pointer.totalCount());
                logMap.put("java_heap_used", heapUsed);

                logMap.put("iteration", iteration + (args.startingCheckpoint == null ? 0 : args.startingCheckpoint));
                trainingLogger.logStep(logMap);
                // long gpuMemUsedNvidia,
                // long gpuMemTotalNvidia,
                // int gpuUtilNvidia,
                // int gpuTempNvidia,
                // long torchAllocatedBytesPeak,
                // long torchReservedBytesPeak,
                // long torchActiveBytesPeak,
                // long torchInactiveSplitBytesCurrent,
                // long torchInactiveSplitBytesPeak,
                // long torchRequestedBytesCurrent,
                // long torchRequestedBytesPeak,
                // long torchNumAllocRetries,
                // long torchNumOoms,
                // long javaCppRegisteredBytes,
                // long javaCppRegisteredCount,
                // long osAvailablePhysicalBytes,
                // long osTotalPhysicalBytes,
                // boolean javaCppDeallocatorThreadAlive
                logMap.clear();
            } catch (Exception e) {
                LOGGER.error("Failed to log training metrics: {}", e.getMessage());
            }
        }

        nextValue.close();
        lastGAELam.close();
        returns.close();
        bObs.close();
        bServerObs.close();
        bLogProbs.close();
        bActions.close();
        bDones.close();
        bAdvantages.close();
        bReturns.close();
        bValues.close();
        bLearnerMasks.close();
        envinds.close();
        flatinds.close();
        if (initialLSTMState != null) {
            initialLSTMState.close();
            initialLSTMState = null;
        }
        scope.close();


        if (!args.featureFlags.contains(ExperimentConfig.FeatureFlag.MINIMAL_LOGGING)) {
            leakLogger.nativeAllocationSnapshot(iteration);
            leakLogger.iterEnd(iteration);
        }

        int completedIteration = iteration + (args.startingCheckpoint == null ? 0 : args.startingCheckpoint);
        try {
            historicalOpponents.logResults(trainingLogger, completedIteration);
        } catch (java.io.IOException e) {
            LOGGER.error("Failed to log historical matches: {}", e.getMessage());
        }

        if ((args.checkpointInterval > 0 && completedIteration % args.checkpointInterval == 0)
            || (args.snapshotInterval > 0 && completedIteration % args.snapshotInterval == 0)) {
            Path savePath = model.saveCheckpoint(completedIteration);
            historicalOpponents.capture(savePath, completedIteration);
        }

        if (iteration % 500 == 0) {
            LOGGER.info("Cleaning up native memory...");
            System.gc();
            Pointer.deallocateReferences();
            torch_cuda.getAllocator().emptyCache();
        }

        iteration++;
    }

}
