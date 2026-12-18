package com.tenbitmelon.machinelearningplayer.environment;

import com.tenbitmelon.machinelearningplayer.ExperimentConfig;
import com.tenbitmelon.machinelearningplayer.MachineLearningPlayer;
import com.tenbitmelon.machinelearningplayer.agent.Agent;
import com.tenbitmelon.machinelearningplayer.agent.EntityPlayerActionPack;
import com.tenbitmelon.machinelearningplayer.models.LoggedStatistics;
import com.tenbitmelon.machinelearningplayer.models.TrainingManager;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.damagesource.DamageSource;
import net.minecraft.world.damagesource.DamageTypes;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.phys.Vec2;
import net.minecraft.world.phys.Vec3;
import org.bukkit.Bukkit;
import org.bukkit.Chunk;
import org.bukkit.Location;
import org.bukkit.Material;
import org.bukkit.craftbukkit.CraftServer;
import org.bukkit.craftbukkit.inventory.CraftItemStack;
import org.bukkit.enchantments.Enchantment;
import org.bukkit.inventory.ItemStack;

import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.CompletableFuture;

import static com.tenbitmelon.machinelearningplayer.MachineLearningPlayer.CURRENT_MODE;
import static com.tenbitmelon.machinelearningplayer.MachineLearningPlayer.WORLD;
import static com.tenbitmelon.machinelearningplayer.util.Utils.*;

public class MinecraftEnvironment {

    public static final int NORMALIZATION_DISTANCE = 15;
    public static final int MIN_TICKS_ARROW_FIRED = 4;
    public static final int MIN_TICKS_FULL_DRAW = 20;
    private static int nextEnvironmentId = 0;
    public final Vec3 centerPosition;
    public final int posX;
    public final int posZ;
    public final int environmentId;
    private final int[][] heightMap = new int[32][32];
    public Agent agent;
    public LivingEntity targetEntity;
    public Action lastAction;
    private ExperimentConfig args;
    private int evaluationIteration;
    private MinecraftEnvironment targetEnvironment;
    private double terrainScale = 1f;
    // TextWindow environmentLog;
    private int currentStep = 0;
    private float lastKnownTargetHealth = 0.0f;
    private float lastKnownMyHealth = 0.0f;
    private float lastKnownDistanceToTarget = 0.0f;
    private int ticksActionUse = 0;
    private int lastSlotSelected = 0;
    private boolean arrowWasFired = false;

    public MinecraftEnvironment(ExperimentConfig args) {
        this.args = args;
        this.environmentId = nextEnvironmentId++;

        int[] coords = szudzikUnpairing(this.environmentId / 2);

        generateFloorForChunk(coords[0] * 2, 1, coords[1] * 2, 1);
        generateFloorForChunk(coords[0] * 2, 2, coords[1] * 2, 1);
        generateFloorForChunk(coords[0] * 2, 1, coords[1] * 2, 2);
        generateFloorForChunk(coords[0] * 2, 2, coords[1] * 2, 2);

        this.posX = (coords[0] * 2 + 1) * 16;
        this.posZ = (coords[1] * 2 + 1) * 16;
        double centerX = (coords[0] * 2 + 2) * 16.0;
        double centerZ = (coords[1] * 2 + 2) * 16.0;

        this.centerPosition = new Vec3(centerX, 0.0, centerZ);

        Location agentLocation;
        if (this.environmentId % 2 == 0) {
            agentLocation = new Location(WORLD, centerPosition.x - 3.0, 0, centerPosition.z - 7.0);
        } else {
            agentLocation = new Location(WORLD, centerPosition.x + 3.0, 0, centerPosition.z - 7.0);
        }

        MinecraftServer server = ((CraftServer) Bukkit.getServer()).getServer();
        CompletableFuture<Agent> completableFuture = Agent.spawn(server, agentLocation);
        completableFuture.whenComplete((agent, throwable) -> {
            if (throwable == null) {
                this.agent = agent;
                if (targetEntity != null) this.reset();
            }
        });
    }

    public static double[] getRandomPointInCircle(double minDist, double maxDist) {
        if (minDist < 0 || maxDist <= minDist) {
            throw new IllegalArgumentException("Invalid min/max distance");
        }

        double angle = Math.random() * 2 * Math.PI;
        double radius = Math.sqrt(Math.random() * (maxDist * maxDist - minDist * minDist) + minDist * minDist);

        double x = radius * Math.cos(angle);
        double y = radius * Math.sin(angle);
        return new double[]{x, y};
    }

    public void generateFloorForChunk(int chunkX, int xChunkOffset, int chunkZ, int zChunkOffset) {
        Chunk chunk = WORLD.getChunkAt(chunkX + xChunkOffset, chunkZ + zChunkOffset);
        chunk.load();
        chunk.setForceLoaded(true);

        int i = (int) (Math.random() * 15);
        Material randomConcrete = new Material[]{
            Material.WHITE_CONCRETE,
            Material.ORANGE_CONCRETE,
            Material.MAGENTA_CONCRETE,
            Material.LIGHT_BLUE_CONCRETE,
            Material.YELLOW_CONCRETE,
            Material.LIME_CONCRETE,
            Material.PINK_CONCRETE,
            Material.GRAY_CONCRETE,
            Material.LIGHT_GRAY_CONCRETE,
            Material.CYAN_CONCRETE,
            Material.PURPLE_CONCRETE,
            Material.BLUE_CONCRETE,
            Material.BROWN_CONCRETE,
            Material.GREEN_CONCRETE,
            Material.RED_CONCRETE
        }[i];
        Material randomWool = new Material[]{
            Material.WHITE_WOOL,
            Material.ORANGE_WOOL,
            Material.MAGENTA_WOOL,
            Material.LIGHT_BLUE_WOOL,
            Material.YELLOW_WOOL,
            Material.LIME_WOOL,
            Material.PINK_WOOL,
            Material.GRAY_WOOL,
            Material.LIGHT_GRAY_WOOL,
            Material.CYAN_WOOL,
            Material.PURPLE_WOOL,
            Material.BLUE_WOOL,
            Material.BROWN_WOOL,
            Material.GREEN_WOOL,
            Material.RED_WOOL
        }[i];

        int startX = chunk.getX() * 16;
        int startZ = chunk.getZ() * 16;

        int currChunkId = szudzikPairing(chunk.getX(), chunk.getZ());
        int posXChunkId = szudzikPairing(chunk.getX() + 1, chunk.getZ());
        int posZChunkId = szudzikPairing(chunk.getX(), chunk.getZ() + 1);
        int posXZChunkId = szudzikPairing(chunk.getX() + 1, chunk.getZ() + 1);
        int salt = Bukkit.getCurrentTick();

        double heightA = hashInt(currChunkId + salt) * 8 * terrainScale;
        double heightB = hashInt(posXChunkId + salt) * 8 * terrainScale;
        double heightC = hashInt(posZChunkId + salt) * 8 * terrainScale;
        double heightD = hashInt(posXZChunkId + salt) * 8 * terrainScale;

        double area = 128.0;

        for (int offsetX = 0; offsetX < 16; offsetX++) {
            for (int offsetZ = 0; offsetZ < 16; offsetZ++) {
                int worldX = startX + offsetX;
                int worldZ = startZ + offsetZ;

                int baseY;

                if (offsetX + offsetZ >= 16) {
                    // BDC side
                    double areaBPD = 16.0 * (16 - offsetX) / 2.0;
                    double areaPCD = 16.0 * (16 - offsetZ) / 2.0;
                    double areaBCP = area - areaBPD - areaPCD;

                    double barycentricB = areaPCD / area;
                    double barycentricD = areaBCP / area;
                    double barycentricC = areaBPD / area;

                    double heightAtP = barycentricB * heightB + barycentricD * heightD + barycentricC * heightC;
                    baseY = (int) heightAtP;
                } else {
                    // ABC side
                    double areaAPB = offsetZ * 16.0 / 2.0;
                    double areaACP = offsetX * 16.0 / 2.0;
                    double areaPCB = area - areaAPB - areaACP;

                    double barycentricA = areaPCB / area;
                    double barycentricB = areaACP / area;
                    double barycentricC = areaAPB / area;


                    double heightAtP = barycentricA * heightA + barycentricB * heightB + barycentricC * heightC;
                    baseY = (int) heightAtP;
                }

                heightMap[(xChunkOffset - 1) * 16 + offsetX][(zChunkOffset - 1) * 16 + offsetZ] = baseY;

                for (int y = -16; y < 64; y++) {
                    if (y < baseY) {
                        WORLD.getBlockAt(worldX, y, worldZ).setType(Material.BARRIER);
                    } else if (y == baseY) {
                        int gridX = offsetX / 2;
                        int gridZ = offsetZ / 2;
                        boolean isConcreteSquare = (gridX + gridZ) % 2 == 0;

                        WORLD.getBlockAt(worldX, y, worldZ).setType(isConcreteSquare ? randomConcrete : randomWool);
                    } else {
                        WORLD.getBlockAt(worldX, y, worldZ).setType(Material.AIR);
                    }
                }
            }
        }
    }

    public void setTarget(LivingEntity target) {
        this.targetEntity = target;
        this.targetEnvironment = null;
    }

    public void setTarget(MinecraftEnvironment target) {
        this.targetEntity = target.agent;
        this.targetEnvironment = target;
    }

    public ServerObservation getServerObservation() {
        if (CURRENT_MODE != MachineLearningPlayer.Mode.TRAINING) {
            return null;
        }

        return new ServerObservation(
            targetEntity.getHealth() / targetEntity.getMaxHealth(),
            targetEnvironment.agent.getAttackStrengthScale(0.0f),
            (float) Math.clamp(targetEnvironment.ticksActionUse / 20.0, 0f, 1f),
            targetEnvironment.lastAction
        );
    }

    public Observation getObservation() {
        // LOGGER.info("Getting observation for environment " + this.environmentId + " at step " + this.currentStep + ", agent: " + this.agent.getName());
        float pitchScaled = (agent.getXRot() / 90.0f); // Normalize pitch to [-1, 1] where 1 is looking straight up and -1 is looking straight down

        // getYRot is in Degrees
        // yRot expects Radians
        float yawRadians = (float) Math.toRadians(agent.getYRot());
        // yRot rotates clockwise around the Y axis, which is the opposite of what I expected,
        // so we don't need to negate the angle because its already doing that
        Vec3 opponentDirectionWorldSpace = targetEntity.position().subtract(agent.position());
        float opponentDistance = (float) opponentDirectionWorldSpace.length() / NORMALIZATION_DISTANCE;
        opponentDirectionWorldSpace = opponentDirectionWorldSpace.normalize();
        Vec3 opponentDirectionLocalSpace = opponentDirectionWorldSpace.yRot(yawRadians);

        // Opponent velocity
        Vec3 opponentVelocity = targetEntity.getDeltaMovement();
        opponentVelocity = opponentVelocity.multiply(4.0, 1.0, 4.0); // falling from 15 blocks is 26.41 m/s (8 blocks is 20.95 m/s, 1 m/t)
        opponentVelocity = opponentVelocity.yRot(yawRadians);

        // Opponent look direction in agent-local angle space (forward relative to the agent)
        Vec3 opponentLookDirectionLocalSpace = targetEntity.getLookAngle().yRot(yawRadians);

        // Opponent state
        float opponentSlot = targetEntity instanceof ServerPlayer serverPlayer ? serverPlayer.getInventory().getSelectedSlot() : 0;
        boolean opponentSprinting = targetEntity.isSprinting();
        boolean opponentSneaking = targetEntity.isCrouching();
        boolean opponentOnGround = targetEntity.onGround();

        float opponentInvulnerability = targetEntity.invulnerableTime / 20.0f;

        // My Velocity
        Vec3 agentVelocity = agent.getDeltaMovement();
        agentVelocity = agentVelocity.multiply(4.0, 1.0, 4.0); // falling from 15 blocks is 26.41 m/s (8 blocks is 20.95 m/s, 1 m/t)
        agentVelocity = agentVelocity.yRot(yawRadians);

        // Attack cooldown
        float attackStrengthTicker = agent.getAttackStrengthScale(0.0f); // not actually attack cooldown, but it's the damage scaling that I assume is 0-1

        // Use duration
        float useDuration = (float) Math.clamp(ticksActionUse / 20.0, 0f, 1f);

        // My health
        float myHealth = agent.getHealth() / agent.getMaxHealth();
        float myInvulnerability = agent.invulnerableTime / 20.0f;

        // Local height map rotated relative to the agent's orientation, centered on the agent, and normalized by an expected max relative height difference (e.g. 10 blocks)
        float[] localHeightMap = new float[Observation.SIZE_LOCAL_HEIGHT_MAP];
        for (int x = 0; x < 7; x++) {
            for (int z = 0; z < 7; z++) {
                int localX = x - 3;
                int localZ = z - 3;

                Vec3 vec = new Vec3(localX, 0.0, localZ).yRot(-yawRadians);

                int worldX = (int) (agent.getX() + vec.x);
                int worldZ = (int) (agent.getZ() + vec.z);

                // Clamp to the generated area, extending the boundary height into out-of-bounds cells
                int envX = Math.max(0, Math.min(31, worldX - posX));
                int envZ = Math.max(0, Math.min(31, worldZ - posZ));

                // Get the height of the block at this world coordinate
                int blockY = heightMap[envX][envZ];
                float relativeHeight = (float) (blockY - agent.getY());
                localHeightMap[x * 7 + z] = relativeHeight / 10.0f; // Normalize by expected max relative height
            }
        }

        Observation observation = new Observation(
            pitchScaled,
            agent.actionPack.sprinting,
            agent.actionPack.sneaking,
            agent.onGround,
            myHealth,
            myInvulnerability,
            attackStrengthTicker,
            useDuration,
            agentVelocity,
            opponentDirectionLocalSpace,
            opponentDistance,
            opponentVelocity,
            opponentLookDirectionLocalSpace,
            opponentSlot,
            opponentSprinting,
            opponentSneaking,
            opponentOnGround,
            opponentInvulnerability,
            localHeightMap,
            lastAction
        );

        agent.displayObservation(observation);

        return observation;
    }

    public void reset() {
        reset(0);
    }

    public void reset(int initialStep) {
        if (initialStep < 0 || initialStep > Math.max(0, args.maxEnvironmentSteps)) {
            throw new IllegalArgumentException("Initial episode step must be within the episode limit");
        }
        this.currentStep = initialStep;
        this.lastAction = null;

        double minRadius = 3.0;
        double maxRadius = 8.0;
        double yawDeviation = 180.0;

        if (CURRENT_MODE == MachineLearningPlayer.Mode.TRAINING) {
            minRadius = Curriculum.interpolate(TrainingManager.iteration, 0, 3000, 3.0, 4.0);
            maxRadius = Curriculum.interpolate(TrainingManager.iteration, 0, 3000, 8.0, 14.0);

            yawDeviation = Curriculum.interpolate(TrainingManager.iteration, 0, 1000, 20.0, 180.0);

            double newTerrainScale = Curriculum.interpolate((double) (TrainingManager.iteration / 30), 0, 10, 0f, 1f);
            if (newTerrainScale != terrainScale) {
                terrainScale = newTerrainScale;

                int[] coords = szudzikUnpairing(this.environmentId / 2);
                generateFloorForChunk(coords[0] * 2, 1, coords[1] * 2, 1);
                generateFloorForChunk(coords[0] * 2, 2, coords[1] * 2, 1);
                generateFloorForChunk(coords[0] * 2, 1, coords[1] * 2, 2);
                generateFloorForChunk(coords[0] * 2, 2, coords[1] * 2, 2);
            }
        }


        double[] randomPointInCircle = getRandomPointInCircle(minRadius, maxRadius);
        int[] randomPointInCircleInt = {(int) randomPointInCircle[0], (int) randomPointInCircle[1]};
        int height;
        if ((randomPointInCircleInt[0] + 16) < 0 || (randomPointInCircleInt[0] + 16) >= 32 || (randomPointInCircleInt[1] + 16) < 0 || (randomPointInCircleInt[1] + 16) >= 32) {
            height = 8;
        } else {
            height = heightMap[16 + randomPointInCircleInt[0]][16 + randomPointInCircleInt[1]];
        }
        Vec3 agentLocation = centerPosition.add(randomPointInCircle[0], height + 1.0, randomPointInCircle[1]);

        this.agent.reset(agentLocation, yawDeviation);

        agent.getInventory().setSelectedSlot(0);
        ItemStack itemStack = Material.WOODEN_SWORD.asItemType().createItemStack();
        agent.setItemInHand(InteractionHand.MAIN_HAND, ((CraftItemStack) itemStack).handle);
        itemStack = Material.SHIELD.asItemType().createItemStack();
        agent.setItemInHand(InteractionHand.OFF_HAND, ((CraftItemStack) itemStack).handle);
        itemStack = Material.BOW.asItemType().createItemStack();
        itemStack.addEnchantment(Enchantment.INFINITY, 1);
        agent.getInventory().add(((CraftItemStack) itemStack).handle);
        itemStack = Material.ARROW.asItemType().createItemStack();
        itemStack.setAmount(1);
        agent.getInventory().add(((CraftItemStack) itemStack).handle);

        // Assuming that when I get reset, the target is also reset and at full health
        lastKnownTargetHealth = targetEntity.getMaxHealth();
        lastKnownMyHealth = agent.getMaxHealth();
        lastKnownDistanceToTarget = 0.0f;
        ticksActionUse = 0;
        lastSlotSelected = 0;
    }

    public void preTickStep(Action action) {
        lastAction = action;

        this.currentStep++;
        agent.actionPack.stopMovement();
        agent.actionPack.stopAllButUse();

        int sprintingSneaking = action.sprintingSneaking();
        if (sprintingSneaking == 1) {
            // Sprinting
            agent.actionPack.setSprinting(true);
            agent.actionPack.setSneaking(false);
        } else if (sprintingSneaking == 2) {
            // Sneaking
            agent.actionPack.setSprinting(false);
            agent.actionPack.setSneaking(true);
        } else {
            agent.actionPack.setSprinting(false);
            agent.actionPack.setSneaking(false);
        }

        if (action.jumping() == 1) {
            agent.actionPack.start(EntityPlayerActionPack.ActionType.JUMP, EntityPlayerActionPack.Action.once());
        }

        Vec2 rotation = action.lookChange().scale(Action.ROTATION_DEGREES_PER_UNIT);
        agent.actionPack.turn(rotation); // Yaw, Pitch

        int moveForward = action.forwardMoveKey();
        if (moveForward == 1) {
            moveForward = 1;
        } else if (moveForward == 2) {
            moveForward = -1;
        }
        int moveRight = action.strafeMoveKey();
        if (moveRight == 1) {
            moveRight = 1;
        } else if (moveRight == 2) {
            moveRight = -1;
        }

        agent.actionPack.setForward(moveForward);
        agent.actionPack.setStrafing(moveRight);

        int slotChange = action.slotChange();
        agent.getInventory().setSelectedSlot(slotChange);
        if (lastSlotSelected != slotChange) {
            ticksActionUse = 0;
        }

        arrowWasFired = false;
        int attackUse = action.attackUseItem();
        if (attackUse == 2) {
            if (ticksActionUse == 0 || lastSlotSelected != slotChange) {
                agent.actionPack.start(EntityPlayerActionPack.ActionType.USE, EntityPlayerActionPack.Action.continuous());
            }
            ticksActionUse++;
        } else {
            if (lastSlotSelected == 1 && slotChange == 1 && ticksActionUse >= MIN_TICKS_ARROW_FIRED)
                arrowWasFired = true;

            agent.actionPack.stop(EntityPlayerActionPack.ActionType.USE);
            ticksActionUse = 0;
            if (attackUse == 1) {
                agent.actionPack.start(EntityPlayerActionPack.ActionType.ATTACK, EntityPlayerActionPack.Action.once());
            }
        }

        lastSlotSelected = slotChange;
    }

    public StepResult postTickStep() {
        float myHealth = agent.getHealth();
        float targetHealth = targetEntity.getHealth();
        float healthDiff = Math.abs(targetHealth - myHealth);

        DamageSource targetDamageSource = targetEntity.getLastDamageSource();

        float myDamageBlocked = agent.damageBlocked();

        float damageTaken = lastKnownMyHealth - myHealth;
        lastKnownMyHealth = myHealth;

        float damageDealt = lastKnownTargetHealth - targetHealth;
        lastKnownTargetHealth = targetHealth;

        float distanceTo = (float) agent.position().distanceTo(targetEntity.position());
        if (lastKnownDistanceToTarget == 0.0f) {
            lastKnownDistanceToTarget = distanceTo;
        }
        float deltaDistance = lastKnownDistanceToTarget - distanceTo;
        lastKnownDistanceToTarget = distanceTo;

        boolean terminated = false;
        float reward = 0.0f;
        RewardValues rewards = args.rewards;

        if (CURRENT_MODE == MachineLearningPlayer.Mode.TRAINING) {
            reward += TrainingManager.curriculum.holdingBonus(lastSlotSelected) * rewards.slotCurriculum;
        }

        reward += rewards.damageDealt * damageDealt;
        reward += rewards.damageTaken * damageTaken;
        // reward += -0.001f; // timestep cost

        if (lastSlotSelected == 1 && ticksActionUse == MIN_TICKS_FULL_DRAW) {
            reward += rewards.bowFullyCharged;
        }
        if (arrowWasFired) {
            reward += rewards.arrowFired;
        }

        float proximityCurriculumFade = Curriculum.proximityFade(CURRENT_MODE == MachineLearningPlayer.Mode.TRAINING ? TrainingManager.iteration : evaluationIteration);
        reward += rewards.proximity * distanceTo * proximityCurriculumFade;
        reward += rewards.deltaDistance * deltaDistance * proximityCurriculumFade;

        // Reward blocking damage with the shield
        reward += rewards.damageBlocked * myDamageBlocked;

        // Reward aiming at target
        Vec3 directionToTarget = targetEntity.getEyePosition().subtract(agent.getEyePosition()).normalize();
        float targetLooking = (float) agent.getLookAngle().dot(directionToTarget);
        reward += rewards.lookingAtTarget * targetLooking;

        // Hitting with an arrow
        boolean hitTargetWithArrow = false;
        if (damageDealt > 0 && targetDamageSource != null && targetDamageSource.is(DamageTypes.ARROW)) {
            reward += rewards.hittingWithArrow;
            hitTargetWithArrow = true;
        }

        StepResult.Outcome outcome = null;

        if (myHealth <= 0 && targetHealth > 0) {
            // I LOST (I died, other is still up)
            reward += rewards.loss;
            terminated = true;
            outcome = StepResult.Outcome.LOSS;
        } else if (myHealth > 0 && targetHealth <= 0) {
            // I WON (I am alive, other died)
            reward += rewards.win;
            terminated = true;
            outcome = StepResult.Outcome.WIN;
        } else if (myHealth <= 0 && targetHealth <= 0) {
            // DRAW / DOUBLE KO (Both died in the same tick)
            reward += rewards.draw; // Penalty for dying, but not as bad as losing outright
            terminated = true;
            outcome = StepResult.Outcome.DRAW;
        }

        // I shouldn't be awarding because of truncation
        boolean truncated = this.currentStep > this.args.maxEnvironmentSteps;

        Observation observation = getObservation();
        ServerObservation serverObservation = getServerObservation();

        LoggedStatistics stats = new LoggedStatistics();
        stats.addBowSelectedSteps(lastSlotSelected == 1);
        stats.addBowDrawingSteps(lastSlotSelected == 1 && ticksActionUse > 0);
        stats.addBowFullyDrawnSteps(lastSlotSelected == 1 && ticksActionUse >= MIN_TICKS_FULL_DRAW);
        stats.addShieldUsingSteps(lastSlotSelected == 0 && ticksActionUse > 0);
        stats.addDamageDealt(damageDealt);
        stats.addDamageTaken(damageTaken);
        stats.addDamageBlocked(myDamageBlocked);
        stats.addArrowsFired(arrowWasFired);
        stats.addArrowsHit(hitTargetWithArrow);
        if (terminated) stats.addHpDiffOnTerminate(healthDiff);
        stats.addDistanceBetween(distanceTo);

        return new StepResult(
            observation,
            serverObservation,
            reward,
            terminated,
            truncated,
            myHealth,
            targetHealth,
            stats,
            outcome
        );
    }


    public boolean isReady() {
        return agent != null && agent.isReady();
    }


    public record RewardValues(
        float damageTaken,
        float damageDealt,
        float damageBlocked,
        float bowFullyCharged,
        float arrowFired,
        float lookingAtTarget,
        float hittingWithArrow,
        float loss,
        float win,
        float draw,
        float proximity,
        float deltaDistance,
        float slotCurriculum
    ) {

        public RewardValues() {
            this(
                -0.08f,
                0.08f,
                0.01f,
                0.1f,
                0.05f,
                0.004f,
                0.8f,
                -5.0f,
                5.0f,
                -1.0f,
                -0.01f,
                0.0f,
                0.001f
            );
        }

        public RewardValues(Map<Object, Object> map) {
            this(
                value(map, "damageTaken", -0.08f),
                value(map, "damageDealt", 0.08f),
                value(map, "damageBlocked", 0.01f),
                value(map, "bowFullyCharged", 0.1f),
                value(map, "arrowFired", 0.05f),
                value(map, "lookingAtTarget", 0.004f),
                value(map, "hittingWithArrow", 0.8f),
                value(map, "loss", -5.0f),
                value(map, "win", 5.0f),
                value(map, "draw", -1.0f),
                value(map, "proximity", -0.01f),
                value(map, "deltaDistance", 0.0f),
                value(map, "slotCurriculum", 0.001f)
            );
        }

        private static float value(Map<Object, ?> values, String key, float fallback) {
            if (values == null) {
                return fallback;
            }
            Object value = values.get(key);
            if (value instanceof Number number) {
                return number.floatValue();
            }
            if (value == null) {
                return fallback;
            }
            try {
                return Float.parseFloat(String.valueOf(value).trim());
            } catch (NumberFormatException e) {
                return fallback;
            }
        }

        public Map<String, Float> toMap() {
            Map<String, Float> values = new LinkedHashMap<>();
            values.put("damageTaken", damageTaken);
            values.put("damageDealt", damageDealt);
            values.put("damageBlocked", damageBlocked);
            values.put("bowFullyCharged", bowFullyCharged);
            values.put("arrowFired", arrowFired);
            values.put("lookingAtTarget", lookingAtTarget);
            values.put("hittingWithArrow", hittingWithArrow);
            values.put("loss", loss);
            values.put("win", win);
            values.put("draw", draw);
            values.put("proximity", proximity);
            values.put("deltaDistance", deltaDistance);
            values.put("slotCurriculum", slotCurriculum);
            return values;
        }
    }
}
