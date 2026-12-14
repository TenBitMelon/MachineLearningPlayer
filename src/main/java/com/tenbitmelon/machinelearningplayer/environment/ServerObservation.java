package com.tenbitmelon.machinelearningplayer.environment;

import java.util.Arrays;

public class ServerObservation {

    public static final int SIZE_OPPONENT_HEALTH = 1;
    public static final int SIZE_OPPONENT_ATTACK_COOLDOWN = 1;
    public static final int SIZE_OPPONENT_USE_DURATION = 1;
    public static final int SIZE_OPPONENT_ACTION_SPACE = Action.ACTION_SPACE_SIZE;

    public static final int OFFSET_OPPONENT_HEALTH = 0;
    public static final int OFFSET_OPPONENT_ATTACK_COOLDOWN = OFFSET_OPPONENT_HEALTH + SIZE_OPPONENT_HEALTH;
    public static final int OFFSET_OPPONENT_USE_DURATION = OFFSET_OPPONENT_ATTACK_COOLDOWN + SIZE_OPPONENT_ATTACK_COOLDOWN;
    public static final int OFFSET_OPPONENT_ACTION_SPACE = OFFSET_OPPONENT_USE_DURATION + SIZE_OPPONENT_USE_DURATION;

    public static final int SERVER_OBSERVATION_SPACE_SIZE = OFFSET_OPPONENT_ACTION_SPACE + SIZE_OPPONENT_ACTION_SPACE;

    private final float[] data;

    public ServerObservation(
        float opponentHealth,
        float opponentAttackCooldown,
        float opponentUseDuration,
        Action opponentAction) {

        this.data = new float[ServerObservation.SERVER_OBSERVATION_SPACE_SIZE];
        data[OFFSET_OPPONENT_HEALTH] = opponentHealth;
        data[OFFSET_OPPONENT_ATTACK_COOLDOWN] = opponentAttackCooldown;
        data[OFFSET_OPPONENT_USE_DURATION] = opponentUseDuration;
        if (opponentAction != null)
            System.arraycopy(opponentAction.data(), 0, data, OFFSET_OPPONENT_ACTION_SPACE, SIZE_OPPONENT_ACTION_SPACE);
    }

    /**
     * Opponent Health:
     * - Shape: (1,)
     */
    public float[] opponentHealth() {
        return Arrays.copyOfRange(data, OFFSET_OPPONENT_HEALTH, OFFSET_OPPONENT_HEALTH + SIZE_OPPONENT_HEALTH); // (SERVER_OBSERVATION_SPACE_SIZE,) -> (1,)
    }

    /**
     * Opponent Attack Cooldown:
     * - Shape: (1,)
     */
    public float[] opponentAttackCooldown() {
        return Arrays.copyOfRange(data, OFFSET_OPPONENT_ATTACK_COOLDOWN, OFFSET_OPPONENT_ATTACK_COOLDOWN + SIZE_OPPONENT_ATTACK_COOLDOWN); // (SERVER_OBSERVATION_SPACE_SIZE,) -> (1,)
    }

    /**
     * Opponent Use Duration:
     * - Shape: (1,)
     */
    public float[] opponentUseDuration() {
        return Arrays.copyOfRange(data, OFFSET_OPPONENT_USE_DURATION, OFFSET_OPPONENT_USE_DURATION + SIZE_OPPONENT_USE_DURATION); // (SERVER_OBSERVATION_SPACE_SIZE,) -> (1,)
    }

    /**
     * Opponent Action Space:
     * - Shape: (Action.ACTION_SPACE_SIZE,)
     */
    public float[] opponentActionSpace() {
        return Arrays.copyOfRange(data, OFFSET_OPPONENT_ACTION_SPACE, OFFSET_OPPONENT_ACTION_SPACE + SIZE_OPPONENT_ACTION_SPACE); // (SERVER_OBSERVATION_SPACE_SIZE,) -> (ACTION_SPACE_SIZE,)
    }

    public float[] data() {
        return data;
    }

}
