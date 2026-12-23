package com.tenbitmelon.machinelearningplayer.environment;

import net.minecraft.world.phys.Vec3;

import java.util.Arrays;

public class Observation {

    public static final int SIZE_PITCH = 1; // up/down, don't need left/right because all directions are rotationally relative
    public static final int SIZE_SPRINTING = 1;
    public static final int SIZE_SNEAKING = 1;
    public static final int SIZE_ON_GROUND = 1;
    public static final int SIZE_ATTACK_COOLDOWN = 1;
    public static final int SIZE_SHIELD_COOLDOWN = 1;
    public static final int SIZE_USE_DURATION = 1;
    public static final int SIZE_HEALTH = 1;
    public static final int SIZE_INVULNERABILITY = 1;
    public static final int SIZE_VELOCITY_VEC = 3;
    public static final int SIZE_OPPONENT_DIRECTION_VEC = 3;
    public static final int SIZE_OPPONENT_DISTANCE = 1;
    public static final int SIZE_OPPONENT_VELOCITY_VEC = 3;
    public static final int SIZE_OPPONENT_LOOK_DIRECTION_VEC = 3;
    public static final int SIZE_OPPONENT_SLOT = 1;
    public static final int SIZE_OPPONENT_SPRINTING = 1;
    public static final int SIZE_OPPONENT_SNEAKING = 1;
    public static final int SIZE_OPPONENT_ON_GROUND = 1;
    public static final int SIZE_OPPONENT_INVULNERABILITY = 1;
    public static final int SIZE_OPPONENT_SHIELD_USING = 1;
    public static final int SIZE_ACTION_SPACE = Action.ACTION_SPACE_SIZE;
    public static final int SIZE_LOCAL_HEIGHT_MAP = 7 * 7; // 7x7 grid of blocks around the agent, each block is represented by its height relative to the agent's feet. This need to be the last

    public static final int OFFSET_PITCH = 0;
    public static final int OFFSET_SPRINTING = OFFSET_PITCH + SIZE_PITCH;
    public static final int OFFSET_SNEAKING = OFFSET_SPRINTING + SIZE_SPRINTING;
    public static final int OFFSET_ON_GROUND = OFFSET_SNEAKING + SIZE_SNEAKING;
    public static final int OFFSET_ATTACK_COOLDOWN = OFFSET_ON_GROUND + SIZE_ON_GROUND;
    public static final int OFFSET_SHIELD_COOLDOWN = OFFSET_ATTACK_COOLDOWN + SIZE_ATTACK_COOLDOWN;
    public static final int OFFSET_USE_DURATION = OFFSET_SHIELD_COOLDOWN + SIZE_SHIELD_COOLDOWN;
    public static final int OFFSET_HEALTH = OFFSET_USE_DURATION + SIZE_USE_DURATION;
    public static final int OFFSET_INVULNERABILITY = OFFSET_HEALTH + SIZE_HEALTH;
    public static final int OFFSET_VELOCITY_VEC = OFFSET_INVULNERABILITY + SIZE_INVULNERABILITY;
    public static final int OFFSET_OPPONENT_DIRECTION_VEC = OFFSET_VELOCITY_VEC + SIZE_VELOCITY_VEC;
    public static final int OFFSET_OPPONENT_DISTANCE = OFFSET_OPPONENT_DIRECTION_VEC + SIZE_OPPONENT_DIRECTION_VEC;
    public static final int OFFSET_OPPONENT_VELOCITY_VEC = OFFSET_OPPONENT_DISTANCE + SIZE_OPPONENT_DISTANCE;
    public static final int OFFSET_OPPONENT_LOOK_DIRECTION_VEC = OFFSET_OPPONENT_VELOCITY_VEC + SIZE_OPPONENT_VELOCITY_VEC;
    public static final int OFFSET_OPPONENT_SLOT = OFFSET_OPPONENT_LOOK_DIRECTION_VEC + SIZE_OPPONENT_LOOK_DIRECTION_VEC;
    public static final int OFFSET_OPPONENT_SPRINTING = OFFSET_OPPONENT_SLOT + SIZE_OPPONENT_SLOT;
    public static final int OFFSET_OPPONENT_SNEAKING = OFFSET_OPPONENT_SPRINTING + SIZE_OPPONENT_SPRINTING;
    public static final int OFFSET_OPPONENT_ON_GROUND = OFFSET_OPPONENT_SNEAKING + SIZE_OPPONENT_SNEAKING;
    public static final int OFFSET_OPPONENT_INVULNERABILITY = OFFSET_OPPONENT_ON_GROUND + SIZE_OPPONENT_ON_GROUND;
    public static final int OFFSET_OPPONENT_SHIELD_USING = OFFSET_OPPONENT_INVULNERABILITY + SIZE_OPPONENT_INVULNERABILITY;
    public static final int OFFSET_ACTION_SPACE = OFFSET_OPPONENT_SHIELD_USING + SIZE_OPPONENT_SHIELD_USING;
    public static final int OFFSET_LOCAL_HEIGHT_MAP = OFFSET_ACTION_SPACE + SIZE_ACTION_SPACE;

    public static final int OBSERVATION_SPACE_SIZE = OFFSET_LOCAL_HEIGHT_MAP + SIZE_LOCAL_HEIGHT_MAP;

    private final float[] data;

    public Observation(
        float pitch, boolean sprinting, boolean sneaking, boolean onGround, float health, float invulnerability,
        float attackCooldown, float shieldCooldown, float useDuration,
        Vec3 velocity, Vec3 opponentDirectionVec, float opponentDistance, Vec3 opponentVelocityVec, Vec3 opponentLookDirectionVec,
        float opponentSlot, boolean opponentSprinting, boolean opponentSneaking, boolean opponentOnGround, float opponentInvulnerability,
        boolean opponentShieldUsing,
        float[] localHeightMap, Action action) {

        this.data = new float[Observation.OBSERVATION_SPACE_SIZE];
        data[OFFSET_PITCH] = pitch;
        data[OFFSET_SPRINTING] = sprinting ? 1.0f : 0.0f;
        data[OFFSET_SNEAKING] = sneaking ? 1.0f : 0.0f;
        data[OFFSET_ON_GROUND] = onGround ? 1.0f : 0.0f;
        data[OFFSET_ATTACK_COOLDOWN] = attackCooldown;
        data[OFFSET_SHIELD_COOLDOWN] = shieldCooldown;
        data[OFFSET_USE_DURATION] = useDuration;
        data[OFFSET_HEALTH] = health;
        data[OFFSET_INVULNERABILITY] = invulnerability;
        data[OFFSET_VELOCITY_VEC] = (float) velocity.x;
        data[OFFSET_VELOCITY_VEC + 1] = (float) velocity.y;
        data[OFFSET_VELOCITY_VEC + 2] = (float) velocity.z;
        data[OFFSET_OPPONENT_DIRECTION_VEC] = (float) opponentDirectionVec.x;
        data[OFFSET_OPPONENT_DIRECTION_VEC + 1] = (float) opponentDirectionVec.y;
        data[OFFSET_OPPONENT_DIRECTION_VEC + 2] = (float) opponentDirectionVec.z;
        data[OFFSET_OPPONENT_DISTANCE] = opponentDistance;
        data[OFFSET_OPPONENT_VELOCITY_VEC] = (float) opponentVelocityVec.x;
        data[OFFSET_OPPONENT_VELOCITY_VEC + 1] = (float) opponentVelocityVec.y;
        data[OFFSET_OPPONENT_VELOCITY_VEC + 2] = (float) opponentVelocityVec.z;
        data[OFFSET_OPPONENT_LOOK_DIRECTION_VEC] = (float) opponentLookDirectionVec.x;
        data[OFFSET_OPPONENT_LOOK_DIRECTION_VEC + 1] = (float) opponentLookDirectionVec.y;
        data[OFFSET_OPPONENT_LOOK_DIRECTION_VEC + 2] = (float) opponentLookDirectionVec.z;
        data[OFFSET_OPPONENT_SLOT] = opponentSlot;
        data[OFFSET_OPPONENT_SPRINTING] = opponentSprinting ? 1.0f : 0.0f;
        data[OFFSET_OPPONENT_SNEAKING] = opponentSneaking ? 1.0f : 0.0f;
        data[OFFSET_OPPONENT_ON_GROUND] = opponentOnGround ? 1.0f : 0.0f;
        data[OFFSET_OPPONENT_INVULNERABILITY] = opponentInvulnerability;
        data[OFFSET_OPPONENT_SHIELD_USING] = opponentShieldUsing ? 1.0f : 0.0f;
        System.arraycopy(localHeightMap, 0, data, OFFSET_LOCAL_HEIGHT_MAP, SIZE_LOCAL_HEIGHT_MAP);
        if (action != null) System.arraycopy(action.data(), 0, data, OFFSET_ACTION_SPACE, SIZE_ACTION_SPACE);
    }

    /**
     * Pitch:
     * - Shape: (1,)
     */
    public float[] pitch() {
        return Arrays.copyOfRange(data, OFFSET_PITCH, OFFSET_PITCH + SIZE_PITCH); // (OBSERVATION_SPACE_SIZE,) -> (1,)
    }

    /**
     * Sprinting:
     * - Shape: (1,)
     */
    public float[] sprinting() {
        return Arrays.copyOfRange(data, OFFSET_SPRINTING, OFFSET_SPRINTING + SIZE_SPRINTING); // (OBSERVATION_SPACE_SIZE,) -> (1,)
    }

    /**
     * Sneaking:
     * - Shape: (1,)
     */
    public float[] sneaking() {
        return Arrays.copyOfRange(data, OFFSET_SNEAKING, OFFSET_SNEAKING + SIZE_SNEAKING); // (OBSERVATION_SPACE_SIZE,) -> (1,)
    }

    /**
     * On Ground:
     * - Shape: (1,)
     */
    public float[] onGround() {
        return Arrays.copyOfRange(data, OFFSET_ON_GROUND, OFFSET_ON_GROUND + SIZE_ON_GROUND); // (OBSERVATION_SPACE_SIZE,) -> (1,)
    }


    /**
     * Opponent Direction Vec:
     * - Shape: (3,)
     */
    public float[] opponentDirectionVec() {
        return Arrays.copyOfRange(data, OFFSET_OPPONENT_DIRECTION_VEC, OFFSET_OPPONENT_DIRECTION_VEC + SIZE_OPPONENT_DIRECTION_VEC); // (OBSERVATION_SPACE_SIZE,) -> (3,)
    }

    /**
     * Opponent Distance:
     * - Shape: (1,)
     */
    public float[] opponentDistance() {
        return Arrays.copyOfRange(data, OFFSET_OPPONENT_DISTANCE, OFFSET_OPPONENT_DISTANCE + SIZE_OPPONENT_DISTANCE); // (OBSERVATION_SPACE_SIZE,) -> (1,)
    }

    /**
     * Opponent Velocity Vec:
     * - Shape: (3,)
     */
    public float[] opponentVelocityVec() {
        return Arrays.copyOfRange(data, OFFSET_OPPONENT_VELOCITY_VEC, OFFSET_OPPONENT_VELOCITY_VEC + SIZE_OPPONENT_VELOCITY_VEC); // (OBSERVATION_SPACE_SIZE,) -> (3,)
    }

    /**
     * Opponent Look Direction Vec (in agent-local angle space):
     * - Shape: (3,)
     */
    public float[] opponentLookDirectionVec() {
        return Arrays.copyOfRange(data, OFFSET_OPPONENT_LOOK_DIRECTION_VEC, OFFSET_OPPONENT_LOOK_DIRECTION_VEC + SIZE_OPPONENT_LOOK_DIRECTION_VEC); // (OBSERVATION_SPACE_SIZE,) -> (3,)
    }

    /**
     * Attack Cooldown:
     * - Shape: (1,)
     */
    public float[] attackCooldown() {
        return Arrays.copyOfRange(data, OFFSET_ATTACK_COOLDOWN, OFFSET_ATTACK_COOLDOWN + SIZE_ATTACK_COOLDOWN); // (OBSERVATION_SPACE_SIZE,) -> (1,)
    }

    /**
     * Remaining shield cooldown fraction: 0 when ready, 1 when just disabled.
     */
    public float[] shieldCooldown() {
        return Arrays.copyOfRange(data, OFFSET_SHIELD_COOLDOWN, OFFSET_SHIELD_COOLDOWN + SIZE_SHIELD_COOLDOWN);
    }

    /**
     * Use Duration:
     * - Shape: (1,)
     */
    public float[] useDuration() {
        return Arrays.copyOfRange(data, OFFSET_USE_DURATION, OFFSET_USE_DURATION + SIZE_USE_DURATION); // (OBSERVATION_SPACE_SIZE,) -> (1,)
    }

    public float[] health() {
        return Arrays.copyOfRange(data, OFFSET_HEALTH, OFFSET_HEALTH + SIZE_HEALTH);
    }

    public float[] invulnerability() {
        return Arrays.copyOfRange(data, OFFSET_INVULNERABILITY, OFFSET_INVULNERABILITY + SIZE_INVULNERABILITY);
    }

    public float[] velocityVec() {
        return Arrays.copyOfRange(data, OFFSET_VELOCITY_VEC, OFFSET_VELOCITY_VEC + SIZE_VELOCITY_VEC);
    }

    public float[] opponentSlot() {
        return Arrays.copyOfRange(data, OFFSET_OPPONENT_SLOT, OFFSET_OPPONENT_SLOT + SIZE_OPPONENT_SLOT);
    }

    public float[] opponentSprinting() {
        return Arrays.copyOfRange(data, OFFSET_OPPONENT_SPRINTING, OFFSET_OPPONENT_SPRINTING + SIZE_OPPONENT_SPRINTING);
    }

    public float[] opponentSneaking() {
        return Arrays.copyOfRange(data, OFFSET_OPPONENT_SNEAKING, OFFSET_OPPONENT_SNEAKING + SIZE_OPPONENT_SNEAKING);
    }

    public float[] opponentOnGround() {
        return Arrays.copyOfRange(data, OFFSET_OPPONENT_ON_GROUND, OFFSET_OPPONENT_ON_GROUND + SIZE_OPPONENT_ON_GROUND);
    }

    public float[] opponentInvulnerability() {
        return Arrays.copyOfRange(data, OFFSET_OPPONENT_INVULNERABILITY, OFFSET_OPPONENT_INVULNERABILITY + SIZE_OPPONENT_INVULNERABILITY);
    }

    public float[] previousAction() {
        return Arrays.copyOfRange(data, OFFSET_ACTION_SPACE, OFFSET_ACTION_SPACE + SIZE_ACTION_SPACE);
    }

    /** Whether the opponent is actively using a shield, including its raising delay. */
    public float[] opponentShieldUsing() {
        return Arrays.copyOfRange(data, OFFSET_OPPONENT_SHIELD_USING, OFFSET_OPPONENT_SHIELD_USING + SIZE_OPPONENT_SHIELD_USING);
    }


    /**
     * Local Height Map:
     * - Shape: (49,) representing a 7x7 grid of blocks around the agent, each block is represented by its height relative to the agent's feet
     */
    public float[] localHeightMap() {
        return Arrays.copyOfRange(data, OFFSET_LOCAL_HEIGHT_MAP, OFFSET_LOCAL_HEIGHT_MAP + SIZE_LOCAL_HEIGHT_MAP); // (OBSERVATION_SPACE_SIZE,) -> (49,)
    }

    public float[] data() {
        return data;
    }

}
