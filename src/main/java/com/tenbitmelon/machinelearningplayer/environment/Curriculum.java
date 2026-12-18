package com.tenbitmelon.machinelearningplayer.environment;

import com.tenbitmelon.machinelearningplayer.ExperimentConfig;
import com.tenbitmelon.machinelearningplayer.models.TrainingManager;

public class Curriculum {
    public static final double USAGE_SMOOTHING = 0.1;
    private long bowSteps;
    private long swordSteps;
    private double bowUsage = 0.5;

    public static double interpolate(double t, double min, double max) {
        return min + (max - min) * Math.clamp(t, 0.0, 1.0);
    }

    public static double interpolate(double t, double start, double end, double min, double max) {
        if (!Double.isFinite(start) || !Double.isFinite(end) || end <= start) {
            throw new IllegalArgumentException("Curriculum end must be after start");
        }
        return interpolate((t - start) / (end - start), min, max);
    }

    public static float proximityFade(int iteration) {
        if (!TrainingManager.args.featureFlags.contains(ExperimentConfig.FeatureFlag.PROXIMITY_CURRICULUM)) return 1;
        return (float) Curriculum.interpolate(iteration, 100, 600, 1.0, 0.25);
    }

    public void recordSlot(int slot) {
        if (slot == 0) swordSteps++;
        else if (slot == 1) bowSteps++;
    }

    public void update() {
        long total = bowSteps + swordSteps;
        if (total > 0) {
            bowUsage += USAGE_SMOOTHING * ((double) bowSteps / total - bowUsage);
        }
        bowSteps = 0;
        swordSteps = 0;
    }

    public double bowUsage() {
        return bowUsage;
    }

    public float holdingBonus(int slot) {
        double imbalance = slot == 1 ? 1.0 - 2.0 * bowUsage
            : slot == 0 ? 2.0 * bowUsage - 1.0 : 0.0;
        return (float) Math.clamp(imbalance, 0.0, 1.0);
    }
}
