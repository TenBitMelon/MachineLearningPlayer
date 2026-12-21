package com.tenbitmelon.machinelearningplayer.util.distributions;

import org.bytedeco.pytorch.NoGradGuard;
import org.bytedeco.pytorch.LongOptional;
import org.bytedeco.pytorch.Tensor;
import org.bytedeco.pytorch.TensorVector;
import org.bytedeco.pytorch.global.torch;

public class Categorical implements AutoCloseable {

    public static final LongOptional LONG_n1 = new LongOptional(-1).retainReference();
    public static final LongOptional LONG_0 = new LongOptional(0).retainReference();
    public static final LongOptional LONG_1 = new LongOptional(1).retainReference();

    private final Tensor logits;
    private final Tensor probs;

    public Categorical(Tensor logits) {
        this.logits = torch.log_softmax(logits, -1);
        this.probs = this.logits.exp();
    }

    public Tensor sample() {
        try (NoGradGuard ignored = new NoGradGuard();
             Tensor noise = torch.empty_like(this.probs)) {
            noise.exponential_();
            try (Tensor scores = this.probs.div(noise)) {
                return scores.argmax(LONG_n1, false); // (batch..., numEvents) -> (batch...)
            }
        }
    }

    /*
    def log_prob(self, value):
        if self._validate_args:
            self._validate_sample(value)
        value = value.long().unsqueeze(-1)
        value, log_pmf = torch.broadcast_tensors(value, self.logits)
        value = value[..., :1]
        return log_pmf.gather(-1, value).squeeze(-1)
     */

    public Tensor logProb(Tensor value) {
        Tensor longValue = value.to(torch.ScalarType.Long);
        Tensor unsqueezed = longValue.unsqueeze(-1); // (batch,) -> (batch, 1)
        TensorVector vector = new TensorVector(unsqueezed, this.logits);
        TensorVector broadcasted = torch.broadcast_tensors(vector);
        Tensor broadFirst = broadcasted.get(0);
        Tensor log_pmf = broadcasted.get(1);
        Tensor sliced = broadFirst.slice(-1, LONG_0, LONG_1, 1);
        Tensor gathered = log_pmf.gather(-1, sliced);
        Tensor squeezed = gathered.squeeze(-1); // (batch, 1) -> (batch,)

        longValue.close();
        unsqueezed.close();
        vector.close();
        broadcasted.close();
        broadFirst.close();
        log_pmf.close();
        sliced.close();
        gathered.close();

        return squeezed;
    }


    /*
    def entropy(self):
        min_real = torch.finfo(self.logits.dtype).min
        logits = torch.clamp(self.logits, min=min_real)
        p_log_p = logits * self.probs
        return -p_log_p.sum(-1)
     */

    public Tensor entropy() {
        Tensor pLogP = this.logits.mul(this.probs);
        Tensor summed = pLogP.sum(-1);
        Tensor entropy = summed.neg();
        pLogP.close();
        summed.close();
        return entropy;
    }

    public void close() {
        this.logits.close();
        this.probs.close();
    }
}
