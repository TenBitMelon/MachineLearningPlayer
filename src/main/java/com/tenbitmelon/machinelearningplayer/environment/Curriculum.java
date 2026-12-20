package com.tenbitmelon.machinelearningplayer.environment;

public class Curriculum {
    public static double interpolate(double t, double min, double max) {
        return min + (max - min) * Math.clamp(t, 0.0, 1.0);
    }

    public static double interpolate(double t, double start, double end, double min, double max) {
        if (!Double.isFinite(start) || !Double.isFinite(end) || end <= start) {
            throw new IllegalArgumentException("Curriculum end must be after start");
        }
        return interpolate((t - start) / (end - start), min, max);
    }
}
