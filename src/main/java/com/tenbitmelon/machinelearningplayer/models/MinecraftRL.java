package com.tenbitmelon.machinelearningplayer.models;

import com.tenbitmelon.machinelearningplayer.ExperimentConfig;
import com.tenbitmelon.machinelearningplayer.environment.Observation;
import com.tenbitmelon.machinelearningplayer.environment.ServerObservation;
import com.tenbitmelon.machinelearningplayer.util.distributions.Categorical;
import com.tenbitmelon.machinelearningplayer.util.distributions.Normal;
import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.javacpp.PointerScope;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.Module;
import org.bytedeco.pytorch.global.torch;

import javax.annotation.Nullable;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

import static com.tenbitmelon.machinelearningplayer.MachineLearningPlayer.LOGGER;
import static com.tenbitmelon.machinelearningplayer.environment.Action.OFFSET_LOOK_CHANGE;
import static com.tenbitmelon.machinelearningplayer.environment.Action.ROTATION_DEGREES_PER_UNIT;
import static com.tenbitmelon.machinelearningplayer.environment.Action.SIZE_LOOK_CHANGE;

public class MinecraftRL extends Module {

    private static final ScalarOptional SCALAR_n5 = new ScalarOptional(new Scalar(-5.0f));
    private static final ScalarOptional SCALAR_2 = new ScalarOptional(new Scalar(2.0f));
    private static final ScalarOptional ROTATION_LOG_STD_MIN = new ScalarOptional(new Scalar(Math.log(0.5 / ROTATION_DEGREES_PER_UNIT)));
    private static final ScalarOptional ROTATION_LOG_STD_MAX = new ScalarOptional(new Scalar(Math.log(15.0 / ROTATION_DEGREES_PER_UNIT)));
    private static final Scalar SCALAR_0 = new Scalar(0);
    private static final int SO_HIDDEN_SIZE = 32;
    final ExperimentConfig args;
    final SequentialImpl network;
    final LinearImpl networkInputLinear;
    final SequentialImpl soNetwork;
    final LSTMImpl lstm;
    final SequentialImpl localHeightmapConv;
    final LinearImpl actorCategorical;
    final int actorCategoricalSize;
    final int actor3CategorySize;
    final int actor2CategorySize;
    final LinearImpl actorContinuousMeans;
    final Tensor actorContinuousLogSTD;
    @Nullable
    final Tensor rotationLogStdWeight;
    final LinearImpl critic;
    final Device device;

    public MinecraftRL(ExperimentConfig args, Device device) {
        this(args, device, true);
    }

    public MinecraftRL(ExperimentConfig args, Device device, boolean initializeWeights) {
        this.device = device;
        this.args = args;
        /*
         // Conv2d for local heightmaps
        self.local_heightmap_conv = nn.Sequential(
            layer_init(nn.Conv2d(1, 4, kernel_size=3, stride=1, padding=0)),
            nn.Tanh(),
            nn.Flatten(),
            layer_init(nn.Linear(5 * 5 * 4, 16)),
            nn.Tanh(),
         */

        SequentialImpl localHeightmapConv = new SequentialImpl();

        // Conv2d Input size = [B, 1, 7, 7]
        Conv2dOptions conv2dOptions = new Conv2dOptions(1, 4, new LongPointer(3, 3));
        Conv2dImpl conv2d = new Conv2dImpl(conv2dOptions);
        localHeightmapConv.push_back("height_conv_conv2d", conv2d);

        TanhImpl convTanh1 = new TanhImpl();
        localHeightmapConv.push_back("height_conv_tanh1", convTanh1);

        FlattenImpl flatten = new FlattenImpl();
        localHeightmapConv.push_back("height_conv_flatten", flatten);

        int observationHeightSizeOut = 16;
        int observationHeightSizeIn = 4 * 5 * 5; // 4 channels, 5x5 output from conv2d

        LinearImpl convLinear = createLinearLayer(observationHeightSizeIn, observationHeightSizeOut, device, initializeWeights);
        localHeightmapConv.push_back("height_conv_linear", convLinear);

        TanhImpl convTanh2 = new TanhImpl();
        localHeightmapConv.push_back("height_conv_tanh2", convTanh2);

        register_module("height_conv", localHeightmapConv);
        this.localHeightmapConv = localHeightmapConv;

        /*
        other_features_dim = 128
        self.network = nn.Sequential(
           layer_init(nn.Linear(obs_shape, 64)),
           nn.Tanh(),
           layer_init(nn.Linear(64, 64)),
           nn.Tanh(),
        )
        */

        long observationSize = Observation.OBSERVATION_SPACE_SIZE - Observation.SIZE_LOCAL_HEIGHT_MAP + observationHeightSizeOut; // 16 is the output size of the local heightmap conv layers

        LinearImpl networkLinear1 = createLinearLayer(observationSize, 64, device, initializeWeights);
        this.networkInputLinear = networkLinear1;
        TanhImpl networkTanh1 = new TanhImpl();
        LinearImpl networkLinear2 = createLinearLayer(64, 64, device, initializeWeights);
        TanhImpl networkTanh2 = new TanhImpl();

        SequentialImpl network = new SequentialImpl();
        network.push_back("network_linear1", networkLinear1);

        if (args.featureFlags.contains(ExperimentConfig.FeatureFlag.LAYER_NORM)) {
            LayerNormOptions layerNormOptions = new LayerNormOptions(new LongVector(new long[]{64}));
            LayerNormImpl layerNorm = new LayerNormImpl(layerNormOptions);
            network.push_back("network_layer_norm", layerNorm);
        }


        network.push_back("network_tanh1", networkTanh1);
        network.push_back("network_linear2", networkLinear2);
        network.push_back("network_tanh2", networkTanh2);

        register_module("network", network);
        this.network = network;


        /*
        Privileged information for the critic only
         */

        long serverObservationSize = ServerObservation.SERVER_OBSERVATION_SPACE_SIZE;

        LinearImpl soLinear1 = createLinearLayer(serverObservationSize, 64, device, initializeWeights);
        TanhImpl soTanh1 = new TanhImpl();
        LinearImpl soLinear2 = createLinearLayer(64, SO_HIDDEN_SIZE, device, initializeWeights);
        TanhImpl soTanh2 = new TanhImpl();

        SequentialImpl soNetwork = new SequentialImpl();
        soNetwork.push_back("so_linear1", soLinear1);


        if (args.featureFlags.contains(ExperimentConfig.FeatureFlag.LAYER_NORM)) {
            LayerNormOptions layerNormOptions = new LayerNormOptions(new LongVector(new long[]{64}));
            LayerNormImpl layerNorm = new LayerNormImpl(layerNormOptions);
            soNetwork.push_back("so_layer_norm", layerNorm);
        }


        soNetwork.push_back("so_tanh1", soTanh1);
        soNetwork.push_back("so_linear2", soLinear2);
        soNetwork.push_back("so_tanh2", soTanh2);

        register_module("so_network", soNetwork);
        this.soNetwork = soNetwork;


        /*
        self.lstm = nn.LSTM(64, 64)
        for name, param in self.lstm.named_parameters():
            if "bias" in name:
                nn.init.constant_(param, 0)
            elif "weight" in name:
                nn.init.orthogonal_(param, 1.0)
        */

        int lstmSize = 64;
        LSTMImpl lstm = new LSTMImpl(64, lstmSize);
        if (initializeWeights) {
            StringVector keys = lstm.named_parameters().keys();
            for (int i = 0; i < keys.size(); i++) {
                String name = keys.get(i).getString();
                Tensor param = lstm.named_parameters().get(name);
                if (name.contains("bias")) {
                    torch.constant_(param, new Scalar(0.0f));
                } else if (name.contains("weight")) {
                    orthogonal_(param, (float) Math.sqrt(1.0), device);
                }
            }
        }

        register_module("lstm", lstm);
        this.lstm = lstm;


        /*
        self.x_actor = layer_init(nn.Linear(64, 3), std=0.01)
        self.y_actor = layer_init(nn.Linear(64, 3), std=0.01)

        self.rot_mean = layer_init(nn.Linear(64, 1), std=0.01)
        self.rot_logstd = nn.Parameter(torch.ones(1) * -1.0)
        */

        this.actor3CategorySize = 3 + // Forward Move Keys
            3 + // Strafing Move Keys
            3 + // Sprint & Sneak Keys | no sprint/sneak, sprint, sneak
            3; // Attack & Use Item | no attack/use, attack, use
        this.actor2CategorySize = 2 + // Jump Key | no jump, jump
            2; // Slot | slot 0, slot 1
        this.actorCategoricalSize = this.actor3CategorySize + this.actor2CategorySize;

        LinearImpl actorCategorical = createLinearLayer(lstmSize, actorCategoricalSize, 0.01f, device, initializeWeights);
        if (initializeWeights) {
            try (NoGradGuard guard = new NoGradGuard()) {
                Tensor categoricalBias = actorCategorical.bias();
                categoricalBias.select(0, actor3CategorySize + 1).fill_(new Scalar(-2.2f));
            }
        }
        register_module("actor_outputs", actorCategorical);
        this.actorCategorical = actorCategorical;

        LinearImpl actorContinuousMeans = createLinearLayer(lstmSize, 2, 0.01f, device, initializeWeights); // yaw mean and pitch mean
        register_module("actor_continuous_means", actorContinuousMeans);
        this.actorContinuousMeans = actorContinuousMeans;

        Tensor continuousLogSTD = torch.ones(new long[]{2}, new TensorOptions(torch.ScalarType.Float)).mul(new Scalar(-1.0f));
        register_parameter("actor_continuous_logstd", continuousLogSTD);
        this.actorContinuousLogSTD = continuousLogSTD;

        this.rotationLogStdWeight = torch.zeros(new long[]{SIZE_LOOK_CHANGE, lstmSize}, continuousLogSTD.options());
        register_parameter("actor_continuous_logstd_weight", rotationLogStdWeight);

        /*
        self.critic = layer_init(nn.Linear(64, 1), std=1)
        */

        LinearImpl criticLinear = createLinearLayer(lstmSize + SO_HIDDEN_SIZE, 1, 1.0f, device, initializeWeights);
        register_module("critic", criticLinear);
        this.critic = criticLinear;

    }

    static void orthogonal_(Tensor tensor, float std, Device device) {
        // if tensor.ndimension() < 2:
        //  raise ValueError("Only tensors with 2 or more dimensions are supported")

        if (tensor.ndimension() < 2) {
            throw new IllegalArgumentException("Only tensors with 2 or more dimensions are supported");
        }

        // if tensor.numel() == 0:
        //     # no-op
        //     return tensor

        if (tensor.numel() == 0) {
            return;
        }

        Device originalDevice = tensor.device();

        // rows = tensor.size(0)
        // cols = tensor.numel() // rows
        // flattened = tensor.new_empty((rows, cols)).normal_(0, 1, generator=generator)

        long rows = tensor.size(0);
        long cols = tensor.numel() / rows;
        Tensor flattened = torch.empty(rows, cols).normal_(0, 1, null);

        // if rows < cols:
        //     flattened.t_()

        if (rows < cols) {
            flattened.t_(); // (rows, cols) -> (cols, rows)
            // long temp = rows;
            // rows = cols;
            // cols = temp;
        }

        // # Compute the qr factorization
        // q, r = torch.linalg.qr(flattened)
        // # Make Q uniform according to https://arxiv.org/pdf/math-ph/0609050.pdf
        // d = torch.diag(r, 0)
        // ph = d.sign()
        // q *= ph

        // Move tensor to GPU because LAPACK is not available on CPU in libtorch Java
        flattened = flattened.to(device, torch.ScalarType.Float);
        T_TensorTensor_T qr = torch.linalg_qr(flattened);

        Tensor qGpu = qr.get0();
        Tensor rGpu = qr.get1();
        Tensor dGpu = torch.diag(rGpu, 0);
        Tensor phGpu = dGpu.sign();
        qGpu = qGpu.mul(phGpu); // Make Q uniform according to the paper

        // if rows < cols:
        //     q.t_()

        if (rows < cols) {
            qGpu.t_(); // (rows, cols) -> (cols, rows)
        }

        // with torch.no_grad():
        //     tensor.view_as(q).copy_(q)
        //     tensor.mul_(gain)

        Tensor q = qGpu.to(originalDevice, torch.ScalarType.Float);

        try (NoGradGuard noGradGuard = new NoGradGuard()) {
            tensor.view_as(q).copy_(q); // Copy the orthogonal matrix to the tensor
            tensor.mul_(new Scalar(std)); // Scale the tensor by the standard deviation
        }
    }

    static LinearImpl createLinearLayer(long inputsDim, long outputDims, float std, Device device) {
        return createLinearLayer(inputsDim, outputDims, std, device, true);
    }

    static LinearImpl createLinearLayer(long inputsDim, long outputDims, float std, Device device, boolean initializeWeights) {
        LinearImpl layer = new LinearImpl(inputsDim, outputDims);

        if (initializeWeights) {
            orthogonal_(layer.weight(), std, device);
            torch.constant_(layer.bias(), new Scalar(0.0f));
        }
        return layer;
    }

    static LinearImpl createLinearLayer(long inputsDim, long outputDims, Device device) {
        return createLinearLayer(inputsDim, outputDims, device, true);
    }

    static LinearImpl createLinearLayer(long inputsDim, long outputDims, Device device, boolean initializeWeights) {
        float root2 = (float) Math.sqrt(2.0);
        return createLinearLayer(inputsDim, outputDims, root2, device, initializeWeights);
    }

    /**
     * Tensor observation is [B, OBSERVATION_SPACE_SIZE]
     * A null done mask for single step with an already masked input state.
     */
    public States getStates(Tensor observationTensor, @Nullable Tensor serverObservationTensor,
                            LSTMState lstmState, @Nullable Tensor done) {
        if (done == null && observationTensor.size(0) != lstmState.hiddenState.size(1) && observationTensor.dim() != 1) {
            throw new IllegalArgumentException("A multi-step sequence requires a done mask");
        }
        PointerScope scope = new PointerScope();
        /*
        height = x[:, -self.local_heightmap_conv[0][0].in_channels * self.local_heightmap_conv[0][0].kernel_size[0] ** 2 :].reshape(-1, 1, 7, 7)
        height_features = self.local_heightmap_conv(height).reshape(-1, 16)

        remaining_obs = x[:, :-self.local_heightmap_conv[0][0].in_channels * self.local_heightmap_conv[0][0].kernel_size[0] ** 2]
        observation = torch.cat([remaining_obs, height_features], dim=1)
        hidden = self.network(observation)
         */
        if (observationTensor.dim() == 1) {
            observationTensor = observationTensor.unsqueeze(0); // (OBSERVATION_SPACE_SIZE,) -> (1, OBSERVATION_SPACE_SIZE)
        }

        Tensor localHeightMap = observationTensor.narrow(1, Observation.OFFSET_LOCAL_HEIGHT_MAP, Observation.SIZE_LOCAL_HEIGHT_MAP); // (B, OBSERVATION_SPACE_SIZE) -> (B, 49)
        Tensor localHeightMapReshaped = localHeightMap.reshape(-1, 1, 7, 7); // (B, 49) -> (B, 1, 7, 7)
        Tensor heightFeatures = this.localHeightmapConv.forward(localHeightMapReshaped); // size (B, 16)

        Tensor remainingObs = observationTensor.narrow(1, 0, Observation.OFFSET_LOCAL_HEIGHT_MAP); // (B, OBSERVATION_SPACE_SIZE) -> (B, OBSERVATION_SPACE_SIZE - 49)

        // TODO: Remove this. its a patch to make the older runs work in eval
        // checkpoints without shield cooldown and opponent shield observations.
        try (Tensor inputWeight = networkInputLinear.weight()) {
            if (serverObservationTensor == null && inputWeight.size(1) == 50 && remainingObs.size(1) + 16 == 52) {
                try (Tensor beforeCooldown = remainingObs.narrow(1, 0, Observation.OFFSET_SHIELD_COOLDOWN);
                     Tensor betweenShieldFeatures = remainingObs.narrow(1, Observation.OFFSET_SHIELD_COOLDOWN + 1,
                         Observation.OFFSET_OPPONENT_SHIELD_USING - Observation.OFFSET_SHIELD_COOLDOWN - 1);
                     Tensor afterShieldUsing = remainingObs.narrow(1, Observation.OFFSET_OPPONENT_SHIELD_USING + 1,
                         Observation.OFFSET_LOCAL_HEIGHT_MAP - Observation.OFFSET_OPPONENT_SHIELD_USING - 1);
                     TensorVector legacyFeatures = new TensorVector(beforeCooldown, betweenShieldFeatures, afterShieldUsing)) {
                    Tensor legacyObs = torch.cat(legacyFeatures, 1);

                    remainingObs.close();
                    remainingObs = legacyObs;
                }
            }
        }

        TensorVector combinedObsTensors = new TensorVector(remainingObs, heightFeatures);
        Tensor combinedObs = torch.cat(combinedObsTensors, 1); // (B, OBSERVATION_SPACE_SIZE - 49) + (B, 16) -> (B, OBSERVATION_SPACE_SIZE - 49 + 16)
        combinedObsTensors.close();

        Tensor hidden = this.network.forward(combinedObs); // size (B, 64)
        localHeightMap.close();
        localHeightMapReshaped.close();
        heightFeatures.close();
        remainingObs.close();
        combinedObs.close();

        /*
        batch_size = lstm_state[0].shape[1]
        hidden = hidden.reshape((-1, batch_size, self.lstm.input_size))
        done = done.reshape((-1, batch_size))
        new_hidden = []
         */

        Tensor startingHiddenState = lstmState.hiddenState();
        long batchSize = startingHiddenState.size(1); // batchSize
        hidden = hidden.reshape(-1, batchSize, this.lstm.options().input_size().get()); // (batchSize, 64) -> (1, batchSize, input_size)
        if (done != null) done = done.reshape(-1, batchSize);

        if (hidden.size(0) == 1) {
            LSTMState input = done == null
                ? lstmState
                : lstmState.masked(torch.ones_like(done).sub_(done));
            T_TensorT_TensorTensor_T_T output;
            try (T_TensorTensor_T forwardState = new T_TensorTensor_T(input.hiddenState(), input.cellState())) {
                output = lstm.forward(hidden, forwardState);
            }

            Tensor features = output.get0().flatten(0, 1);
            T_TensorTensor_T next = output.get1();

            LSTMState state = new LSTMState(next.get0(), next.get1());
            return finishStates(scope, features, state, serverObservationTensor);
        }

        TensorVector newHidden = new TensorVector();

        Tensor hiddenState = startingHiddenState.clone();
        Tensor cellState = lstmState.cellState().clone();

        Tensor ones = torch.ones_like(done, new TensorOptions(device), null); // size (B, batchSize)
        Tensor oneSubDone = ones.sub_(done); // size (B, batchSize)

        Tensor doneAny = done.any(1);
        TensorVector doneWhere = torch.where(doneAny);
        Tensor doneIndices = doneWhere.get(0);
        Tensor gt = doneIndices.gt(SCALAR_0);
        Tensor maskedSelect = doneIndices.masked_select(gt);
        Tensor splitIndices = maskedSelect.cpu();
        doneAny.close();
        doneWhere.close();
        doneIndices.close();
        gt.close();
        maskedSelect.close();
        TensorVector hiddenSegments = torch.tensor_split(hidden, splitIndices, 0);
        TensorVector oneSubDoneSegments = torch.tensor_split(oneSubDone, splitIndices, 0);
        splitIndices.close();

        for (int i = 0; i < hiddenSegments.size(); i++) {
            Tensor hiddenSingle = hiddenSegments.get(i); // [1, batchSize, input_size]
            Tensor doneSingle = oneSubDoneSegments.get(i); // [1, batchSize]

            Tensor segmentStartDone = doneSingle.get(0); // [8]
            Tensor doneView = segmentStartDone.view(1, batchSize, 1); // (batchSize) -> (1, batchSize, 1)

            T_TensorTensor_T inputState = new T_TensorTensor_T(
                doneView.mul(hiddenState),
                doneView.mul(cellState)
            );

            T_TensorT_TensorTensor_T_T newLSTMState = this.lstm.forward(hiddenSingle, inputState);
            hiddenSingle.close();
            doneSingle.close();
            segmentStartDone.close();
            doneView.close();
            inputState.close();

            newHidden.push_back(newLSTMState.get0());

            T_TensorTensor_T outState = newLSTMState.get1();
            hiddenState.close();
            cellState.close();
            hiddenState = outState.get0();
            cellState = outState.get1();
        }

        hiddenSegments.close();
        oneSubDoneSegments.close();


        /*
        new_hidden = torch.flatten(torch.cat(new_hidden), 0, 1)
         */
        Tensor cat = torch.cat(newHidden);
        Tensor newHiddenTensor = torch.flatten(cat, 0, 1);  // (seqLen, batchSize, input_size) -> (seqLen * batchSize, input_size)
        cat.close();
        for (int i = 0; i < newHidden.size(); i++) {
            newHidden.get(i).close();
        }
        newHidden.close();
        return finishStates(scope, newHiddenTensor,
            new LSTMState(hiddenState.clone(), cellState.clone()), serverObservationTensor);
    }

    private States finishStates(PointerScope scope, Tensor newHiddenTensor, LSTMState lstmState1,
                                @Nullable Tensor serverObservationTensor) {
        newHiddenTensor.retainReference();
        lstmState1.retainReference();
        Tensor soHiddenTensor = serverObservationTensor == null ? null : this.soNetwork.forward(serverObservationTensor);  // size (B, SO_HIDDEN_SIZE)
        if (soHiddenTensor != null) soHiddenTensor.retainReference();

        scope.close();

        /*
        return new_hidden, lstm_state
         */
        return new States(newHiddenTensor, soHiddenTensor, lstmState1);
    }

    public Tensor getValue(Tensor observation, Tensor serverObservation, LSTMState lstmState, Tensor done) {
        try (States states = getStates(observation, serverObservation, lstmState, done)) {
            return getValue(states);
        }
    }

    public Tensor getValue(States states) {
        /*
        hidden, _ = self.get_states(x, lstm_state, done)
         */

        TensorVector combinedHidden = new TensorVector(states.newHiddenTensor, states.soHiddenTensor);
        Tensor criticInput = torch.cat(combinedHidden, -1);

        /*
        return self.critic(hidden)
         */
        Tensor forward = this.critic.forward(criticInput);

        criticInput.close();
        combinedHidden.close();

        return forward;
    }

    FrozenActor fuseActor() {
        try (PointerScope scope = new PointerScope(); NoGradGuard ignored = new NoGradGuard()) {
            Tensor weight = torch.cat(new TensorVector(actorCategorical.weight(), actorContinuousMeans.weight(), rotationLogStdWeight), 0);
            Tensor bias = torch.cat(new TensorVector(actorCategorical.bias(), actorContinuousMeans.bias(), actorContinuousLogSTD), 0);
            weight.retainReference();
            bias.retainReference();

            return new FrozenActor(weight, bias);
        }
    }

    ActionAndLSTM getActionAndLSTM(Tensor observation, LSTMState lstmState, Tensor done) {
        return sampleAction(getStates(observation, null, lstmState, done), null);
    }

    ActionAndLSTM historicalStep(Tensor observation, LSTMState maskedState, FrozenActor actor) {
        return sampleAction(getStates(observation, null, maskedState, null), actor);
    }

    private ActionAndLSTM sampleAction(States states, @Nullable FrozenActor actor) {
        Tensor action = getActionProbsEntropy(states, null, false, false, null, null, actor).action();
        states.closeHidden();
        return new ActionAndLSTM(action, states.lstmState);
    }

    private ActionProbsEntropy getActionProbsEntropy(States states, @Nullable Tensor action, boolean returnProbs,
                                                     boolean returnEntropy, @Nullable Tensor rotationStdOut, @Nullable Tensor entropyOut,
                                                     @Nullable FrozenActor actor) {
        Tensor hidden = states.newHiddenTensor; // (seqLen * batchSize, input_size)

        PointerScope scope = new PointerScope();

        /*
        x_logits = self.x_actor(hidden)
        y_logits = self.y_actor(hidden)
        x_probs = Categorical(logits=x_logits)
        y_probs = Categorical(logits=y_logits)
         */

        Tensor fused = actor == null ? null : torch.linear(hidden, actor.weight(), actor.bias());
        Tensor actorOutputLogits = fused == null ? actorCategorical.forward(hidden)
            : fused.narrow(-1, 0, actorCategoricalSize);// (batchSize, actorOutputSize)

        Tensor action3Logits = actorOutputLogits.narrow(-1, 0, actor3CategorySize); // (batchSize, actor3CategorySize)
        Tensor action3LogitsShaped = action3Logits.reshape(-1, actor3CategorySize / 3, 3); // (batchSize, actor3CategorySize/3, 3)

        Tensor action2Logits = actorOutputLogits.narrow(-1, actor3CategorySize, actor2CategorySize); // (batchSize, actor2CategorySize)
        Tensor action2LogitsShaped = action2Logits.reshape(-1, actor2CategorySize / 2, 2); // (batchSize, actor2CategorySize/2, 2)
        Tensor action2LogitsPadded = torch.pad(action2LogitsShaped, new long[]{0, 1}, "constant", new DoubleOptional(-1e9f));

        Tensor actionLogitsCombined = torch.cat(new TensorVector(action3LogitsShaped, action2LogitsPadded), 1); // (batchSize, actor3CategorySize/3 + actor2CategorySize/2, 3)
        Categorical categoricalActionsProbs = new Categorical(actionLogitsCombined);

        actorOutputLogits.close();
        action3Logits.close();
        action3LogitsShaped.close();
        action2Logits.close();
        action2LogitsShaped.close();
        action2LogitsPadded.close();
        actionLogitsCombined.close();

        /*
        rot_mean = self.rot_mean(hidden).squeeze(-1)  # (batch,)
        rot_std = torch.exp(self.rot_logstd)
        rot_dist = Normal(rot_mean, rot_std)
         */

        Tensor continuousMeans = fused == null ? actorContinuousMeans.forward(hidden)
            : fused.narrow(-1, actorCategoricalSize, SIZE_LOOK_CHANGE); // (batchSize, 2)
        Tensor continuousStds;  // (2,)
        try (Tensor logits = fused == null ? torch.linear(hidden, rotationLogStdWeight, actorContinuousLogSTD)
            : fused.narrow(-1, actorCategoricalSize + SIZE_LOOK_CHANGE, SIZE_LOOK_CHANGE);
             Tensor bounded = torch.clamp(logits, ROTATION_LOG_STD_MIN, ROTATION_LOG_STD_MAX)) {
            continuousStds = torch.exp(bounded);
        }
        if (rotationStdOut != null) rotationStdOut.copy_(continuousStds); // TODO

        Normal continuousDist = new Normal(continuousMeans, continuousStds);


        /*
        if action is None:
            x_action = x_probs.sample()
            y_action = y_probs.sample()
            rot_action = rot_dist.sample()

            action = torch.stack([x_action.float(), y_action.float(), rot_action], dim=1)
        else:
            # when actions are provided from the buffer, first two may be floats that encode indices
            x_action = action[:, 0].long()
            y_action = action[:, 1].long()
            rot_action = action[:, 2].to(rot_mean.dtype)
         */

        Tensor categoricalActions;
        Tensor continuousActions;

        if (action == null) {
            categoricalActions = categoricalActionsProbs.sample(); // LongTensor
            continuousActions = continuousDist.sample(); // FloatTensor

            // ! THIS MUST MATCH THE ORDER IN Action CLASS
            Tensor categoricalActionFloat = categoricalActions.to(torch.ScalarType.Float);

            TensorVector tensorVector = new TensorVector(
                categoricalActionFloat,
                continuousActions
            );
            action = torch.cat(tensorVector, -1); // (numEnvs,) x8 -> (numEnvs, 8)
            categoricalActionFloat.close();
            tensorVector.close();
        } else {
            // ! THIS MUST MATCH THE ORDER IN Action CLASS
            Tensor categoricalActionsNarrow = action.narrow(-1, 0, OFFSET_LOOK_CHANGE); // (numEnvs, 8) -> (numEnvs, 6)
            categoricalActions = categoricalActionsNarrow.to(torch.ScalarType.Long);
            categoricalActionsNarrow.close();

            Tensor continuousActionsNarrow = action.narrow(1, OFFSET_LOOK_CHANGE, SIZE_LOOK_CHANGE); // (numEnvs, 8) -> (numEnvs, 2)
            continuousActions = continuousActionsNarrow.to(continuousMeans.dtype());
            continuousActionsNarrow.close();
        }

        /*
        x_logprob = x_probs.log_prob(x_action)
        y_logprob = y_probs.log_prob(y_action)
        rot_logprob = rot_dist.log_prob(rot_action)

        logprobs = x_logprob + y_logprob + rot_logprob
         */

        Tensor totalLogProbs = null;
        if (returnProbs) {

            Tensor categoricalActionsLogProbs = categoricalActionsProbs.logProb(categoricalActions);
            Tensor continuousActionsLogProbs = continuousDist.logProb(continuousActions);

            Tensor categoricalLogProbsSum = categoricalActionsLogProbs.sum(-1);
            Tensor continuousLogProbsSum = continuousActionsLogProbs.sum(-1);

            totalLogProbs = categoricalLogProbsSum.add(continuousLogProbsSum);

            categoricalActionsLogProbs.close();
            continuousActions.close();
            categoricalLogProbsSum.close();
            continuousLogProbsSum.close();

            totalLogProbs.retainReference();
        }

        /*
        entropy = x_probs.entropy() + y_probs.entropy() + rot_dist.entropy()
         */

        Tensor totalEntropy = null;
        if (returnEntropy) {
            Tensor categoricalActionEntropy = categoricalActionsProbs.entropy();
            Tensor continuousActionEntropy = continuousDist.entropy();

            if (entropyOut != null) { // TODO
                entropyOut.narrow(-1, 0, OFFSET_LOOK_CHANGE).copy_(categoricalActionEntropy);
                entropyOut.narrow(-1, OFFSET_LOOK_CHANGE, SIZE_LOOK_CHANGE).copy_(continuousActionEntropy);
            }
            Tensor categoricalEntropySum = categoricalActionEntropy.sum(-1);
            Tensor continuousEntropySum = continuousActionEntropy.sum(-1);

            totalEntropy = categoricalEntropySum.add(continuousEntropySum);

            categoricalActionEntropy.close();
            continuousActionEntropy.close();
            categoricalEntropySum.close();
            continuousEntropySum.close();

            totalEntropy.retainReference();
        }

        /*
        return (
            action,
            logprobs,
            entropy,
            self.critic(hidden),
            lstm_state,
        )
         */

        categoricalActionsProbs.close();
        continuousDist.close();
        categoricalActions.close();
        continuousActions.close();

        action.retainReference();

        scope.close();

        return new ActionProbsEntropy(
            action,
            totalLogProbs,
            totalEntropy
        );
    }

    ActionAndValue getActionAndValue(Tensor observation, Tensor serverObservation, LSTMState lstmState, Tensor done, @Nullable Tensor action) {
        return getActionAndValue(observation, serverObservation, lstmState, done, action, null, null);
    }

    ActionAndValue rolloutStep(Tensor observation, Tensor serverObservation, LSTMState maskedState,
                               @Nullable Tensor rotationStdOut, @Nullable Tensor entropyOut) {
        return getActionAndValue(observation, serverObservation, maskedState, null, null, rotationStdOut, entropyOut);
    }

    private ActionAndValue getActionAndValue(Tensor observation, Tensor serverObservation, LSTMState lstmState,
                                             @Nullable Tensor done, @Nullable Tensor action, @Nullable Tensor rotationStdOut, @Nullable Tensor entropyOut) {
        States states = getStates(observation, serverObservation, lstmState, done);

        ActionProbsEntropy actionProbsEntropy = getActionProbsEntropy(states, action, true, true, rotationStdOut, entropyOut, null);
        Tensor value = getValue(states);

        states.closeHidden();

        return new ActionAndValue(actionProbsEntropy.action, actionProbsEntropy.totalLogProbs, actionProbsEntropy.totalEntropy, value, states.lstmState);
    }

    public long getLSTMLayers() {
        return this.lstm.options().num_layers().get();
    }

    public long getLSTMHiddenSize() {
        return this.lstm.options().hidden_size().get();
    }

    public Path saveCheckpoint(int iteration) {
        Path savePath = Path.of("training", args.experimentId, "model_files", iteration + ".pt");

        try (OutputArchive outputArchive = new OutputArchive()) {
            Files.createDirectories(savePath.getParent());

            this.save(outputArchive);
            outputArchive.save_to(savePath.toString());
        } catch (IOException e) {
            throw new RuntimeException("Failed to save model checkpoint", e);
        }

        return savePath;
    }

    public void loadCheckpoint(Integer iteration) {
        if (iteration == null) {
            return;
        }
        loadCheckpoint(Path.of("training/" + args.experimentId + "/model_files/" + iteration + ".pt"));
    }

    /** Load model weights from an checkpoint path. */
    public void loadCheckpoint(Path checkpointPath) {
        LOGGER.info("Loading MinecraftRL checkpoint from {}", checkpointPath);
        try (InputArchive inputArchive = new InputArchive()) {
            inputArchive.load_from(checkpointPath.toString());
            this.load(inputArchive);
        }
    }

    public void copyParametersFrom(MinecraftRL other) {
        if (other == this) {
            return;
        }
        AutogradState.get_tls_state().set_grad_mode(false);

        try (TensorVector parameters = this.parameters(); TensorVector otherPrams = other.parameters()) {
            if (parameters.size() != otherPrams.size()) {
                throw new IllegalArgumentException("Models have different number of parameters");
            }

            for (long i = 0; i < parameters.size(); i++) {
                parameters.get(i).copy_(otherPrams.get(i));
            }
        } finally {
            AutogradState.get_tls_state().set_grad_mode(true);
        }
    }

    record FrozenActor(Tensor weight, Tensor bias) implements AutoCloseable {
        @Override
        public void close() {
            weight.close();
            bias.close();
        }
    }

    /**
     * Holds the state of an LSTM layer.
     * <p>
     * hiddenState Shape (numLstmLayers, numEnvs, hiddenSize)
     * cellState   Shape (numLstmLayers, numEnvs, hiddenSize)
     */
    public static final class LSTMState implements AutoCloseable {
        private T_TensorTensor_T lstmState;
        private Tensor hiddenState;
        private Tensor cellState;

        public LSTMState(T_TensorTensor_T lstmState) {
            this.lstmState = lstmState;
            this.hiddenState = lstmState.get0();
            this.cellState = lstmState.get1();
        }

        public LSTMState(Tensor hiddenState, Tensor cellState) {
            this(new T_TensorTensor_T(hiddenState, cellState));
        }

        public void set(T_TensorTensor_T hNewLstmState1) {
            this.lstmState = hNewLstmState1;
            this.hiddenState = hNewLstmState1.get0();
            this.cellState = hNewLstmState1.get1();
        }

        public Tensor hiddenState() {return hiddenState;}

        public Tensor cellState() {return cellState;}

        public T_TensorTensor_T lstmState() {return lstmState;}

        @Override
        public LSTMState clone() {
            Tensor clonedHidden = this.hiddenState.clone();
            Tensor clonedCell = this.cellState.clone();
            return new LSTMState(clonedHidden, clonedCell);
        }

        @Override
        public void close() {
            this.hiddenState.close();
            this.cellState.close();
            this.lstmState.close();
        }

        public void retainReference() {
            this.hiddenState.retainReference();
            this.cellState.retainReference();
            this.lstmState.retainReference();
        }

        LSTMState masked(Tensor keep) {
            try (Tensor mask = keep.view(1, hiddenState.size(1), 1);
                 Tensor h = hiddenState.mul(mask);
                 Tensor c = cellState.mul(mask)) {
                return new LSTMState(h, c);
            }
        }

        public void copy_(LSTMState lstmState) {
            this.hiddenState.copy_(lstmState.hiddenState());
            this.cellState.copy_(lstmState.cellState());
        }

        public LSTMState reshapeForPickedEnvs(boolean[] picked) {
            byte[] bytes = new byte[picked.length];
            for (int i = 0; i < picked.length; i++) {
                bytes[i] = (byte) (picked[i] ? 1 : 0);
            }

            Tensor pickedTensor = torch.tensor(bytes).to(this.hiddenState.device(), torch.ScalarType.Bool);
            Tensor indices = pickedTensor.nonzero().squeeze(1);

            Tensor pickedHidden = this.hiddenState.index_select(1, indices);
            Tensor pickedCell = this.cellState.index_select(1, indices);
            pickedTensor.close();
            return new LSTMState(pickedHidden, pickedCell);
        }
    }

    /**
     * Holds the new hidden tensor, the privileged server-observation features, and the LSTM state.
     *
     * @param newHiddenTensor Shape (numEnvs, batchSize, hiddenSize)
     * @param soHiddenTensor  Shape (numEnvs, SO_HIDDEN_SIZE), or null when no server observation was provided.
     * @param lstmState       The LSTM state after processing the observation.
     */
    public record States(@Nullable Tensor newHiddenTensor, @Nullable Tensor soHiddenTensor,
                         LSTMState lstmState) implements AutoCloseable {
        @Override
        public void close() {
            if (newHiddenTensor != null) newHiddenTensor.close();
            if (soHiddenTensor != null) soHiddenTensor.close();
            lstmState.close();
        }

        public void closeHidden() {
            if (newHiddenTensor != null) newHiddenTensor.close();
            if (soHiddenTensor != null) soHiddenTensor.close();
        }
    }

    /**
     * Holds the action, total log probabilities, total entropy, value, and LSTM state.
     *
     * @param action        The action tensor.
     * @param totalLogProbs The total log probabilities of the action.
     * @param totalEntropy  The total entropy of the action distribution.
     * @param value         The value tensor from the critic head.
     * @param lstmState     The LSTM state after processing the observation.
     */
    public record ActionAndValue(Tensor action, Tensor totalLogProbs, Tensor totalEntropy, Tensor value,
                                 LSTMState lstmState) implements AutoCloseable {
        @Override
        public void close() {
            action.close();
            totalLogProbs.close();
            totalEntropy.close();
            value.close();
            lstmState.close();
        }
    }

    /**
     * Holds the action, total log probabilities, total entropy.
     *
     * @param action        The action tensor.
     * @param totalLogProbs The total log probabilities of the action.
     * @param totalEntropy  The total entropy of the action distribution.
     */
    public record ActionProbsEntropy(Tensor action, @Nullable Tensor totalLogProbs,
                                     @Nullable Tensor totalEntropy) implements AutoCloseable {
        @Override
        public void close() {
            action.close();
            if (totalLogProbs != null) totalLogProbs.close();
            if (totalEntropy != null) totalEntropy.close();
        }
    }

    /**
     * Holds the action and LSTM state.
     *
     * @param action    The action tensor.
     * @param lstmState The LSTM state after processing the observation.
     */
    public record ActionAndLSTM(Tensor action, LSTMState lstmState) implements AutoCloseable {
        @Override
        public void close() {
            action.close();
            lstmState.close();
        }
    }
}
