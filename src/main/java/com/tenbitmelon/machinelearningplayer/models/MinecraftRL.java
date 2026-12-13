package com.tenbitmelon.machinelearningplayer.models;

import com.tenbitmelon.machinelearningplayer.ExperimentConfig;
import com.tenbitmelon.machinelearningplayer.environment.Observation;
import com.tenbitmelon.machinelearningplayer.util.distributions.Categorical;
import com.tenbitmelon.machinelearningplayer.util.distributions.Normal;
import org.bytedeco.javacpp.LongPointer;
import org.bytedeco.javacpp.PointerScope;
import org.bytedeco.pytorch.*;
import org.bytedeco.pytorch.Module;
import org.bytedeco.pytorch.global.torch;

import javax.annotation.Nullable;
import java.io.File;
import java.nio.file.Path;

import static com.tenbitmelon.machinelearningplayer.MachineLearningPlayer.LOGGER;
import static com.tenbitmelon.machinelearningplayer.environment.Action.OFFSET_LOOK_CHANGE;
import static com.tenbitmelon.machinelearningplayer.environment.Action.SIZE_LOOK_CHANGE;
import static com.tenbitmelon.machinelearningplayer.util.Utils.tensorString;

public class MinecraftRL extends Module {

    private static final ScalarOptional SCALAR_n5 = new ScalarOptional(new Scalar(-5.0f));
    private static final ScalarOptional SCALAR_2 = new ScalarOptional(new Scalar(2.0f));
    final ExperimentConfig args;
    final SequentialImpl network;
    final LSTMImpl lstm;
    final SequentialImpl localHeightmapConv;
    final LinearImpl actorCategorical;
    final int actorCategoricalSize;
    final int actor3CategorySize;
    final int actor2CategorySize;
    final LinearImpl actorContinuousMeans;
    final Tensor actorContinuousLogSTD;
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
        TanhImpl networkTanh1 = new TanhImpl();
        LinearImpl networkLinear2 = createLinearLayer(64, 64, device, initializeWeights);
        TanhImpl networkTanh2 = new TanhImpl();

        SequentialImpl network = new SequentialImpl();
        network.push_back("network_linear1", networkLinear1);

        if (args.featureFlags.contains(ExperimentConfig.FeatureFlag.LAYER_NORM)) {
            LayerNormOptions layerNormOptions = new LayerNormOptions(new LongPointer(64));
            LayerNormImpl layerNorm = new LayerNormImpl(layerNormOptions);
            network.push_back("network_layer_norm", layerNorm);
        }


        network.push_back("network_tanh1", networkTanh1);
        network.push_back("network_linear2", networkLinear2);
        network.push_back("network_tanh2", networkTanh2);

        register_module("network", network);
        this.network = network;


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

        this.actor3CategorySize =
            3 + // Forward Move Keys
                3 + // Strafing Move Keys
                3 + // Sprint & Sneak Keys | no sprint/sneak, sprint, sneak
                3; // Attack & Use Item | no attack/use, attack, use
        this.actor2CategorySize = 2 + // Jump Key | no jump, jump
            2; // Slot | slot 0, slot 1
        this.actorCategoricalSize = this.actor3CategorySize + this.actor2CategorySize;

        LinearImpl actorCategorical = createLinearLayer(lstmSize, actorCategoricalSize, 0.01f, device, initializeWeights);
        register_module("actor_outputs", actorCategorical);
        this.actorCategorical = actorCategorical;

        LinearImpl actorContinuousMeans = createLinearLayer(lstmSize, 2, 0.01f, device, initializeWeights); // yaw mean and pitch mean
        register_module("actor_continuous_means", actorContinuousMeans);
        this.actorContinuousMeans = actorContinuousMeans;

        Tensor continuousLogSTD = torch.ones(new long[]{2}, new TensorOptions(torch.ScalarType.Float)).mul(new Scalar(-1.0f));
        register_parameter("actor_continuous_logstd", continuousLogSTD);
        this.actorContinuousLogSTD = continuousLogSTD;

        /*
        self.critic = layer_init(nn.Linear(64, 1), std=1)
        */

        LinearImpl criticLinear = createLinearLayer(lstmSize, 1, 1.0f, device, initializeWeights);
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

    // Tensor observation is [B, OBSERVATION_SPACE_SIZE]
    public States getStates(Tensor observationTensor, LSTMState lstmState, Tensor done) {
        return getStates(observationTensor, lstmState, done, false);
    }

    public States getStates(Tensor observationTensor, LSTMState lstmState, Tensor done, boolean skipLstm) {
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
        done = done.reshape(-1, batchSize); // (batchSize,) -> (1, batchSize)

        long seqLen = hidden.size(0); // seqLen = B

        TensorVector newHidden = new TensorVector();

        Tensor hiddenState = startingHiddenState.clone();
        Tensor cellState = lstmState.cellState().clone();

        startingHiddenState.close();

        Tensor ones = torch.ones_like(done, new TensorOptions(device), null); // size (B, batchSize)
        Tensor oneSubDone = ones.sub_(done); // size (B, batchSize)

        TensorVector hiddenList = torch.unbind(hidden, 0);
        TensorVector oneSubDoneList = torch.unbind(oneSubDone, 0);

        if (skipLstm) {
            Tensor repeated = hidden.expand(seqLen, batchSize, hidden.size(2)).reshape(
                seqLen * batchSize, hidden.size(2));
            repeated.retainReference();
            hiddenState.retainReference();
            cellState.retainReference();
            LSTMState passthrough = new LSTMState(hiddenState, cellState);
            passthrough.retainReference();
            ones.close();
            oneSubDone.close();
            hiddenList.close();
            oneSubDoneList.close();
            scope.close();
            return new States(repeated, passthrough);
        }

        /*
        for h, d in zip(hidden, done):
            h, lstm_state = self.lstm(
                h.unsqueeze(0),
                (
                    (1.0 - d).view(1, -1, 1) * lstm_state[0],
                    (1.0 - d).view(1, -1, 1) * lstm_state[1],
                ),
            )
            new_hidden += [h]
         */
        for (int i = 0; i < seqLen; i++) {
            Tensor h1 = hiddenList.get(i);
            Tensor h = h1.unsqueeze(0); // (batchSize, input_size) -> (1, batchSize, input_size)
            Tensor d1 = oneSubDoneList.get(i);
            Tensor d = d1
                .view(1, -1, 1); // (batchSize,) -> (1, batchSize, 1)

            Tensor newHiddenState = hiddenState.mul(d); // Hidden state size (1, batchSize, hidden_size)
            Tensor newCellState = cellState.mul(d); // Cell state size (1, batchSize, hidden_size)

            hiddenState.close();
            cellState.close();

            T_TensorTensor_T inputState = new T_TensorTensor_T(newHiddenState, newCellState);
            T_TensorT_TensorTensor_T_T hNew_LSTMState = this.lstm.forward(h, inputState);

            newHiddenState.close();
            newCellState.close();
            h1.close();
            h.close();
            d1.close();
            d.close();
            inputState.close();

            newHidden.push_back(hNew_LSTMState.get0());

            T_TensorTensor_T outState = hNew_LSTMState.get1();
            hiddenState = outState.get0();
            cellState = outState.get1();
        }

        /*
        new_hidden = torch.flatten(torch.cat(new_hidden), 0, 1)
         */
        Tensor cat = torch.cat(newHidden);
        Tensor newHiddenTensor = torch.flatten(cat, 0, 1); // (seqLen, batchSize, input_size) -> (seqLen * batchSize, input_size)
        cat.close();
        for (int i = 0; i < newHidden.size(); i++) {
            newHidden.get(i).close();
        }
        newHidden.close();

        hiddenState = hiddenState.clone();
        cellState = cellState.clone();
        newHiddenTensor.retainReference();

        LSTMState lstmState1 = new LSTMState(hiddenState, cellState);
        lstmState1.retainReference();

        scope.close();

        /*
        return new_hidden, lstm_state
         */
        return new States(newHiddenTensor, lstmState1);
    }

    /**
     * Get the value from the critic head.
     *
     * @param observation Shape: (numEnvs, OBSERVATION_SPACE_SIZE)
     * @param lstmState   LSTM state containing hidden and cell states.
     * @param done        Shape: (numEnvs, 1) - 1 if done, 0 otherwise.
     * @return Shape (numEnvs, 1) - the value for each environment.
     */
    public Tensor getValue(Tensor observation, LSTMState lstmState, Tensor done) {
        /*
        hidden, _ = self.get_states(x, lstm_state, done)
         */

        States states = this.getStates(observation, lstmState, done);
        Tensor hidden = states.newHiddenTensor;


        /*
        return self.critic(hidden)
         */
        Tensor forward = this.critic.forward(hidden);
        states.close();
        return forward;
    }

    public ActionAndValue getActionAndValue(Tensor nextObs, LSTMState nextLstmState, Tensor nextDone) {
        return getActionAndValue(nextObs, nextLstmState, nextDone, null);
    }

    public ActionAndValue getActionAndValue(Tensor observation, LSTMState lstmState, Tensor done,
                                            @Nullable Tensor action) {
        /*
        hidden, lstm_state = self.get_states(x, lstm_state, done)
         */
        States states = this.getStates(observation, lstmState, done);
        Tensor hidden = states.newHiddenTensor; // (seqLen * batchSize, input_size)

        PointerScope scope = new PointerScope();

        /*
        x_logits = self.x_actor(hidden)
        y_logits = self.y_actor(hidden)
        x_probs = Categorical(logits=x_logits)
        y_probs = Categorical(logits=y_logits)
         */

        Tensor actorOutputLogits = this.actorCategorical.forward(hidden);// (batchSize, actorOutputSize)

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

        Tensor continuousMeans = this.actorContinuousMeans.forward(hidden); // (batchSize, 2)
        Tensor continuousStds = torch.exp(torch.clamp(this.actorContinuousLogSTD, SCALAR_n5, SCALAR_2)); // (2,)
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

        Tensor categoricalActionsLogProbs = categoricalActionsProbs.logProb(categoricalActions);
        Tensor continuousActionsLogProbs = continuousDist.logProb(continuousActions);

        Tensor categoricalLogProbsSum = categoricalActionsLogProbs.sum(-1);
        Tensor continuousLogProbsSum = continuousActionsLogProbs.sum(-1);

        Tensor totalLogProbs = categoricalLogProbsSum.add(continuousLogProbsSum);

        categoricalActionsLogProbs.close();
        continuousActions.close();
        categoricalLogProbsSum.close();
        continuousLogProbsSum.close();

        /*
        entropy = x_probs.entropy() + y_probs.entropy() + rot_dist.entropy()
         */

        Tensor categoricalActionEntropy = categoricalActionsProbs.entropy();
        Tensor continuousActionEntropy = continuousDist.entropy();

        Tensor categoricalEntorpySum = categoricalActionEntropy.sum(-1);
        Tensor continuousEntropySum = continuousActionEntropy.sum(-1);

        Tensor totalEntropy = categoricalEntorpySum
            .add(continuousEntropySum);

        categoricalActionEntropy.close();
        continuousActionEntropy.close();
        categoricalEntorpySum.close();
        continuousEntropySum.close();

        /*
        return (
            action,
            logprobs,
            entropy,
            self.critic(hidden),
            lstm_state,
        )
         */

        Tensor value = this.critic.forward(hidden);

        categoricalActionsProbs.close();
        continuousDist.close();
        categoricalActions.close();
        continuousActions.close();

        action.retainReference();
        totalLogProbs.retainReference();
        totalEntropy.retainReference();
        value.retainReference();

        scope.close();

        // states.close();
        states.newHiddenTensor.close();
        hidden.close();

        return new ActionAndValue(
            action,
            totalLogProbs,
            totalEntropy,
            value,
            states.lstmState
        );
    }

    public long getLSTMLayers() {
        return this.lstm.options().num_layers().get();
    }

    public long getLSTMHiddenSize() {
        return this.lstm.options().hidden_size().get();
    }

    public void saveCheckpoint(int iteration) {
        OutputArchive outputArchive = new OutputArchive();
        File folder = new File("training/" + args.experimentId + "/model_files/");
        folder.mkdirs();
        this.save(outputArchive);
        outputArchive.save_to("training/" + args.experimentId + "/model_files/" + iteration + ".pt");
        outputArchive.close();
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
     * Holds the new hidden tensor and the LSTM state after processing an observation.
     *
     * @param newHiddenTensor Shape (numEnvs, batchSize, hiddenSize)
     * @param lstmState       The LSTM state after processing the observation.
     */
    public record States(Tensor newHiddenTensor, LSTMState lstmState) implements AutoCloseable {
        @Override
        public void close() {
            newHiddenTensor.close();
            lstmState.close();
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
}
