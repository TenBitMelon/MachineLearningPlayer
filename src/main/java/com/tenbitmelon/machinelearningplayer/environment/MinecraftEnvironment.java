package com.tenbitmelon.machinelearningplayer.environment;

import com.tenbitmelon.machinelearningplayer.ExperimentConfig;
import com.tenbitmelon.machinelearningplayer.MachineLearningPlayer;
import com.tenbitmelon.machinelearningplayer.agent.Agent;
import com.tenbitmelon.machinelearningplayer.agent.EntityPlayerActionPack;
import com.tenbitmelon.machinelearningplayer.models.LoggedStatistics;
import com.tenbitmelon.machinelearningplayer.models.TrainingManager;
import net.minecraft.core.Direction;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.entity.LivingEntity;
import net.minecraft.world.item.BowItem;
import net.minecraft.world.item.Items;
import net.minecraft.world.phys.Vec2;
import net.minecraft.world.phys.Vec3;
import org.bukkit.Bukkit;
import org.bukkit.Chunk;
import org.bukkit.Location;
import org.bukkit.Material;
import org.bukkit.NamespacedKey;
import org.bukkit.block.Block;
import org.bukkit.entity.Entity;
import org.bukkit.persistence.PersistentDataType;
import org.bukkit.event.entity.EntityDamageByEntityEvent;
import org.bukkit.event.entity.EntityDamageEvent;
import org.bukkit.craftbukkit.CraftServer;
import org.bukkit.craftbukkit.inventory.CraftItemStack;
import org.bukkit.enchantments.Enchantment;
import org.bukkit.entity.Arrow;
import org.bukkit.event.EventHandler;
import org.bukkit.event.EventPriority;
import org.bukkit.event.Listener;
import org.bukkit.event.entity.EntityShootBowEvent;
import org.bukkit.event.entity.ProjectileHitEvent;
import org.bukkit.inventory.ItemStack;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.concurrent.CompletableFuture;

import static com.tenbitmelon.machinelearningplayer.MachineLearningPlayer.CURRENT_MODE;
import static com.tenbitmelon.machinelearningplayer.MachineLearningPlayer.WORLD;
import static com.tenbitmelon.machinelearningplayer.util.Utils.*;
import static net.minecraft.core.Direction.*;

public class MinecraftEnvironment implements Listener {

    public static final int NORMALIZATION_DISTANCE = 15;
    private static final NamespacedKey RELEASE_DISTANCE = new NamespacedKey("mlp", "release_distance");
    private static final NamespacedKey DRAW_FORCE = new NamespacedKey("mlp", "draw_force");
    private static final NamespacedKey EPISODE = new NamespacedKey("mlp", "episode");
    private static int nextEnvironmentId = 0;
    public final Vec3 centerPosition;
    public final int posX;
    public final int posZ;
    public final int environmentId;
    private final ArrayList<Entity> allProjectiles = new ArrayList<>();
    public Agent agent;
    public LivingEntity targetEntity;
    public Action lastAction;
    private int[][] heightMap;
    private ExperimentConfig args;
    private int episode;
    private LoggedStatistics events = new LoggedStatistics();
    private MinecraftEnvironment targetEnvironment;
    private double terrainScale = 1f;
    private int currentStep = 0;
    private float lastKnownMyHealth = 0.0f;
    private float lastKnownDistanceToTarget = 0.0f;
    private boolean fullDrawRewarded = false;
    private boolean fullDrawRewardPending = false;
    private int lastSlotSelected = 0;
    private boolean arrowWasFired = false;
    private boolean hitTargetWithArrow = false;

    public MinecraftEnvironment(ExperimentConfig args) {
        this(args, null);
    }

    public MinecraftEnvironment(ExperimentConfig args, MinecraftEnvironment partner) {
        this.args = args;
        this.environmentId = nextEnvironmentId++;

        int[] coords = szudzikUnpairing(this.environmentId / 2);
        int[] maxCoords = szudzikUnpairing(args.numEnvs / 2 - 1);

        this.posX = (coords[0] * 2 + 1) * 16;
        this.posZ = (coords[1] * 2 + 1) * 16;

        if (partner != null) {
            if (partner.posX != posX || partner.posZ != posZ) {
                throw new IllegalArgumentException("Partners must occupy the same arena");
            }
            heightMap = partner.heightMap;
        } else {
            heightMap = new int[32][32];
            Arrays.stream(heightMap).forEach(row -> Arrays.fill(row, Integer.MIN_VALUE));

            generateFloorForChunk(coords[0] * 2, 1, coords[1] * 2, 1);
            generateFloorForChunk(coords[0] * 2, 2, coords[1] * 2, 1);
            generateFloorForChunk(coords[0] * 2, 1, coords[1] * 2, 2);
            generateFloorForChunk(coords[0] * 2, 2, coords[1] * 2, 2);

            if (coords[0] == 0) {
                generateWallForChunk(coords[0] * 2, 1, coords[1] * 2, 1, WEST);
                generateWallForChunk(coords[0] * 2, 1, coords[1] * 2, 2, WEST);
            }
            if (coords[1] == 0) {
                generateWallForChunk(coords[0] * 2, 1, coords[1] * 2, 1, NORTH);
                generateWallForChunk(coords[0] * 2, 2, coords[1] * 2, 1, NORTH);
            }
            if (coords[0] == maxCoords[0]) {
                generateWallForChunk(coords[0] * 2, 2, coords[1] * 2, 1, EAST);
                generateWallForChunk(coords[0] * 2, 2, coords[1] * 2, 2, EAST);
            }
            if (coords[1] == maxCoords[1]) {
                generateWallForChunk(coords[0] * 2, 1, coords[1] * 2, 2, SOUTH);
                generateWallForChunk(coords[0] * 2, 2, coords[1] * 2, 2, SOUTH);
            }
        }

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
                if (targetEntity != null) resetAgent(0);
            }
        });

        Bukkit.getPluginManager().registerEvents(this, MachineLearningPlayer.PLUGIN);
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

    private static float normalizedUseDuration(LivingEntity entity) {
        return Math.clamp(entity.getTicksUsingItem() / (float) BowItem.MAX_DRAW_DURATION, 0f, 1f);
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

                double areaA;
                double areaB;
                if (offsetX + offsetZ >= 16) {
                    // BDC side
                    areaA = 16.0 * (16 - offsetX) / 2.0; // BPD
                    areaB = 16.0 * (16 - offsetZ) / 2.0; // PCD
                } else {
                    // ABC side
                    areaA = offsetZ * 16.0 / 2.0;
                    areaB = offsetX * 16.0 / 2.0;
                }
                double areaC = area - areaA - areaB; // BCP

                double barycentricA = areaC / area;
                double barycentricB = areaB / area;
                double barycentricC = areaA / area;
                double heightAtP = barycentricA * heightA + barycentricB * heightB + barycentricC * heightC;
                int baseY = (int) heightAtP;

                int prevHeight = heightMap[(xChunkOffset - 1) * 16 + offsetX][(zChunkOffset - 1) * 16 + offsetZ];
                heightMap[(xChunkOffset - 1) * 16 + offsetX][(zChunkOffset - 1) * 16 + offsetZ] = baseY;
                int min = prevHeight == Integer.MIN_VALUE ? -16 : Math.min(prevHeight, baseY);
                int max = prevHeight == Integer.MIN_VALUE ? 64 : Math.max(prevHeight, baseY);

                for (int y = min; y <= max; y++) {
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

    private void generateWallForChunk(int chunkX, int xChunkOffset, int chunkZ, int zChunkOffset, Direction direction) {
        Chunk chunk = WORLD.getChunkAt(chunkX + xChunkOffset, chunkZ + zChunkOffset);
        chunk.load();

        int startX = chunk.getX() * 16 + (direction == EAST ? 16 : -1);
        int startZ = chunk.getZ() * 16 + (direction == SOUTH ? 16 : -1);
        int offsetX = direction == NORTH || direction == SOUTH ? 1 : 0;
        int offsetZ = direction == EAST || direction == WEST ? 1 : 0;

        for (int edge = 0; edge <= 16; edge++) {
            int worldX = startX + offsetX * edge;
            int worldZ = startZ + offsetZ * edge;

            for (int y = -16; y < 2; y++) {
                Block blockAt = WORLD.getBlockAt(worldX, y, worldZ);
                if (!blockAt.getType().equals(Material.AIR)) continue;
                if (y <= 0) blockAt.setType(Material.RED_STAINED_GLASS);
                else blockAt.setType(Material.RESIN_BRICK_WALL);
            }
        }
    }

    public void configureEvaluation(ExperimentConfig config) {
        args = config;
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
            normalizedUseDuration(targetEnvironment.agent),
            targetEnvironment.lastAction
        );
    }

    public Observation getObservation() {
        // LOGGER.info("Getting observation for environment " + this.environmentId + " at step " + this.currentStep + ", agent: " + this.agent.getName());
        float pitchScaled = (agent.getXRot() / 90.0f); // Normalize pitch to [-1, 1]: -1 up, +1 down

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
        boolean opponentShieldUsing = targetEntity.isUsingItem() && targetEntity.getUseItem().is(Items.SHIELD);

        float opponentInvulnerability = targetEntity.invulnerableTime / 20.0f;

        // My Velocity
        Vec3 agentVelocity = agent.getDeltaMovement();
        agentVelocity = agentVelocity.multiply(4.0, 1.0, 4.0); // falling from 15 blocks is 26.41 m/s (8 blocks is 20.95 m/s, 1 m/t)
        agentVelocity = agentVelocity.yRot(yawRadians);

        // Attack cooldown
        float attackStrengthTicker = agent.getAttackStrengthScale(0.0f); // not actually attack cooldown, but it's the damage scaling that I assume is 0-1

        // Use duration
        float useDuration = normalizedUseDuration(agent);

        // My health
        float myHealth = agent.getHealth() / agent.getMaxHealth();
        float myInvulnerability = agent.invulnerableTime / 20.0f;

        // Local height map rotated relative to the agent's orientation, centered on the agent
        float[] localHeightMap = new float[Observation.SIZE_LOCAL_HEIGHT_MAP];
        for (int x = 0; x < 7; x++) {
            for (int z = 0; z < 7; z++) {
                int localX = x - 3;
                int localZ = z - 3;

                Vec3 vec = new Vec3(localX, 0.0, localZ).yRot(-yawRadians);

                int worldX = (int) (agent.getX() + vec.x);
                int worldZ = (int) (agent.getZ() + vec.z);

                // Clamp to the generated area, extending the boundary height into out-of-bounds cells
                int envX = Math.clamp(worldX - posX, 0, 31);
                int envZ = Math.clamp(worldZ - posZ, 0, 31);

                // Get the height of the block at this world coordinate
                int blockY = heightMap[envX][envZ];
                float relativeHeight = (float) (blockY - agent.getY());
                localHeightMap[x * 7 + z] = relativeHeight / 5.0f;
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
            opponentShieldUsing,
            localHeightMap,
            lastAction
        );

        agent.displayObservation(observation);

        return observation;
    }

    public void reset() {
        resetAgent(0);
    }

    public void resetPair(MinecraftEnvironment partner, int initialStep) {
        if (heightMap != partner.heightMap || partner == this) {
            throw new IllegalArgumentException("Expected two agents in the same arena");
        }
        resetAgent(initialStep);
        partner.resetAgent(initialStep);
    }

    private void resetAgent(int initialStep) {
        if (initialStep < 0 || initialStep > Math.max(0, args.maxEnvironmentSteps)) {
            throw new IllegalArgumentException("Initial episode step must be within the episode limit");
        }
        allProjectiles.forEach(Entity::remove);
        allProjectiles.clear();

        this.currentStep = initialStep;
        this.lastAction = null;

        double minRadius = 3.0;
        double maxRadius = 8.0;
        double yawDeviation = 180.0;

        if (CURRENT_MODE == MachineLearningPlayer.Mode.TRAINING) {
            minRadius = Curriculum.interpolate(TrainingManager.iteration, 0, 3000, 1.0, 6.0);
            maxRadius = Curriculum.interpolate(TrainingManager.iteration, 0, 3000, 3.0, 14.0);

            yawDeviation = Curriculum.interpolate(TrainingManager.iteration, 0, 1000, 20.0, 180.0);

            double newTerrainScale = Curriculum.interpolate(TrainingManager.iteration / 30, 0, 10, 0f, 1f);
            if (newTerrainScale != terrainScale) {
                terrainScale = newTerrainScale;

                int[] coords = szudzikUnpairing(this.environmentId / 2);
                generateFloorForChunk(coords[0] * 2, 1, coords[1] * 2, 1);
                generateFloorForChunk(coords[0] * 2, 2, coords[1] * 2, 1);
                generateFloorForChunk(coords[0] * 2, 1, coords[1] * 2, 2);
                generateFloorForChunk(coords[0] * 2, 2, coords[1] * 2, 2);
            }
        }

        double[] point = getRandomPointInCircle(minRadius, maxRadius);
        int x = (int) Math.floor(point[0]);
        int z = (int) Math.floor(point[1]);
        int height = heightMap[16 + x][16 + z];
        Vec3 agentLocation = centerPosition.add(x + 0.5, height + 1.0, z + 0.5);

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
        lastKnownMyHealth = agent.getMaxHealth();
        lastKnownDistanceToTarget = 0.0f;
        fullDrawRewarded = false;
        fullDrawRewardPending = false;
        episode++;
        events = new LoggedStatistics();
        agent.damageBlocked(); // resetting value
        lastSlotSelected = 0;
        arrowWasFired = false;
        hitTargetWithArrow = false;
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
        boolean switchingSlot = agent.getInventory().getSelectedSlot() != slotChange;
        if (switchingSlot) events.switchedSlot();
        int attackUse = action.attackUseItem();

        updateFullDrawReward();
        if (switchingSlot || attackUse != 2) {
            if (switchingSlot && attackUse != 0) {
                agent.stopUsingItem();
            }
            agent.actionPack.stop(EntityPlayerActionPack.ActionType.USE);
            fullDrawRewarded = false;
        }
        agent.getInventory().setSelectedSlot(slotChange);

        if (attackUse == 2) {
            if (!agent.actionPack.hasAction(EntityPlayerActionPack.ActionType.USE)) {
                agent.actionPack.start(EntityPlayerActionPack.ActionType.USE, EntityPlayerActionPack.Action.continuous());
            }
        } else if (attackUse == 1) {
            agent.actionPack.start(EntityPlayerActionPack.ActionType.ATTACK, EntityPlayerActionPack.Action.once());
        }

        lastSlotSelected = slotChange;
    }

    public StepResult postTickStep() {
        float myHealth = agent.getHealth();
        float targetHealth = targetEntity.getHealth();
        float healthDiff = Math.abs(targetHealth - myHealth);

        float myDamageBlocked = agent.damageBlocked();

        float damageTaken = lastKnownMyHealth - myHealth;
        lastKnownMyHealth = myHealth;

        float distanceTo = (float) agent.position().distanceTo(targetEntity.position());
        if (lastKnownDistanceToTarget == 0.0f) {
            lastKnownDistanceToTarget = distanceTo;
        }
        float deltaDistance = lastKnownDistanceToTarget - distanceTo;
        lastKnownDistanceToTarget = distanceTo;

        boolean terminated = false;
        float reward = 0.0f;
        RewardValues rewards = args.rewards;

        reward += rewards.timePenalty;

        LoggedStatistics stats = events;
        events = new LoggedStatistics();
        // TODO: maybe a separate critical-hit bonus.
        reward += rewards.swordDamageDealt * stats.swordDamage();
        reward += rewards.bowDamageDealt * stats.bowDamage();
        reward += rewards.damageTaken * damageTaken;
        // reward += -0.001f; // timestep cost

        updateFullDrawReward();
        if (fullDrawRewardPending) {
            reward += rewards.bowFullyCharged;
            fullDrawRewardPending = false;
        }
        if (arrowWasFired) {
            reward += rewards.arrowFired;
        }

        float proximityCurriculumFade = args.proximityFactor(TrainingManager.iteration);
        reward += rewards.distanceReward(distanceTo, lastSlotSelected) * proximityCurriculumFade;
        reward += rewards.deltaDistance * deltaDistance * proximityCurriculumFade;

        // Reward blocking damage with the shield
        reward += rewards.damageBlocked * myDamageBlocked;

        // Reward aiming at target
        float targetLooking = (float) targetAimCosine();
        float aimReward = (float) (rewards.lookingAtTarget * Math.pow(targetLooking, 3));
        if (aimReward > 0.0f) {
            aimReward *= (float) Curriculum.interpolate(TrainingManager.iteration, 0, 500, 1.0, 0.0);
        }
        reward += aimReward;
        stats.aim(targetLooking, aimReward);

        // Hitting with an arrow
        if (hitTargetWithArrow) {
            reward += rewards.hittingWithArrow;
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
            reward += myHealth / agent.getMaxHealth() * rewards.remainingHealthBonus;
            terminated = true;
            outcome = StepResult.Outcome.WIN;
        } else if (myHealth <= 0 && targetHealth <= 0) {
            // DRAW / DOUBLE KO (Both died in the same tick)
            reward += rewards.draw; // Penalty for dying, but not as bad as losing outright
            terminated = true;
            outcome = StepResult.Outcome.DRAW;
        }

        boolean truncated = !terminated && this.currentStep > this.args.maxEnvironmentSteps;

        Observation observation = getObservation();
        ServerObservation serverObservation = getServerObservation();

        stats.addBowSelectedSteps(lastSlotSelected == 1);
        stats.addBowDrawingSteps(isDrawingBow());
        stats.addBowFullyDrawnSteps(isBowFullyDrawn());
        stats.addShieldUsingSteps(agent.isUsingItem() && agent.getUseItem().is(Items.SHIELD));
        stats.addDamageDealt(stats.swordDamage() + stats.bowDamage());
        stats.addDamageTaken(damageTaken);
        stats.addDamageBlocked(myDamageBlocked);
        stats.addArrowsFired(arrowWasFired);
        stats.addArrowsHit(hitTargetWithArrow);
        if (terminated) stats.addHpDiffOnTerminate(healthDiff);
        stats.addDistanceBetween(distanceTo);

        arrowWasFired = false;
        hitTargetWithArrow = false;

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

    private double targetAimCosine() {
        Vec3 directionToTarget = targetEntity.getEyePosition().subtract(agent.getEyePosition()).normalize();
        return agent.getLookAngle().dot(directionToTarget);
    }

    private boolean isDrawingBow() {
        return agent.isUsingItem() && agent.getUseItem().is(Items.BOW);
    }

    private boolean isBowFullyDrawn() {
        return isDrawingBow() && BowItem.getPowerForTime(agent.getTicksUsingItem()) >= 1.0f;
    }

    private void updateFullDrawReward() {
        if (!isDrawingBow()) {
            fullDrawRewarded = false;
        } else if (!fullDrawRewarded && isBowFullyDrawn()) {
            fullDrawRewarded = true;
            fullDrawRewardPending = true;
        }
    }

    public boolean isReady() {
        return agent != null && agent.isReady();
    }

    @EventHandler(priority = EventPriority.MONITOR, ignoreCancelled = true)
    public void onPlayerFireArrow(EntityShootBowEvent event) {
        if (agent == null) return;
        if (!event.getEntity().equals(this.agent.getBukkitEntity())) return;
        if (targetEntity == null || !(event.getProjectile() instanceof Arrow arrow)) return;
        allProjectiles.add(event.getProjectile());

        float distance = agent.distanceTo(targetEntity);
        var data = arrow.getPersistentDataContainer();
        data.set(RELEASE_DISTANCE, PersistentDataType.FLOAT, distance);
        data.set(DRAW_FORCE, PersistentDataType.FLOAT, event.getForce());
        data.set(EPISODE, PersistentDataType.INTEGER, episode);
        events.shot(distance, event.getForce());
        events.releaseAim(targetAimCosine());

        this.arrowWasFired = true;
    }

    @EventHandler(priority = EventPriority.MONITOR, ignoreCancelled = true)
    public void onArrowHitEvent(ProjectileHitEvent event) {
        if (agent == null || targetEntity == null) return;
        if (!(event.getEntity() instanceof Arrow arrow)) return;
        if (!this.agent.getBukkitEntity().equals(arrow.getShooter())) return;
        if (!this.targetEntity.getBukkitEntity().equals(event.getHitEntity())) return;

        var data = arrow.getPersistentDataContainer();
        if (data.getOrDefault(EPISODE, PersistentDataType.INTEGER, -1) != episode) return;
        events.arrowHit(data.get(RELEASE_DISTANCE, PersistentDataType.FLOAT),
            data.get(DRAW_FORCE, PersistentDataType.FLOAT));

        this.hitTargetWithArrow = true;
    }

    @EventHandler(priority = EventPriority.MONITOR, ignoreCancelled = true)
    public void onDamage(EntityDamageByEntityEvent event) {
        if (agent == null || targetEntity == null) return;
        if (!event.getEntity().equals(targetEntity.getBukkitEntity())) return;
        float damage = Math.min(targetEntity.getHealth(), (float) event.getFinalDamage());
        if (damage <= 0) return;
        if (event.getDamager() instanceof Arrow arrow) {
            if (agent.getBukkitEntity().equals(arrow.getShooter())
                && arrow.getPersistentDataContainer().getOrDefault(EPISODE, PersistentDataType.INTEGER, -1) == episode) {
                events.bowDamage(damage);
            }
        } else if (event.getDamager().equals(agent.getBukkitEntity())
            && event.getCause() == EntityDamageEvent.DamageCause.ENTITY_ATTACK
            && agent.getMainHandItem().is(Items.WOODEN_SWORD)) {
            events.swordHit(agent.distanceTo(targetEntity), damage);
        }
    }

    public record RewardValues(
        float timePenalty,
        float damageTaken,
        float swordDamageDealt,
        float bowDamageDealt,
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
        float swordMinDistance,
        float swordMaxDistance,
        float bowMinDistance,
        float bowMaxDistance,
        float closePenaltyScale,
        float proximityFadeIterations,
        float proximityFloor,
        float remainingHealthBonus
    ) {
        private static final RewardValues DEFAULTS = new RewardValues();

        public RewardValues {
            if (!(0 <= swordMinDistance && swordMinDistance <= swordMaxDistance
                && 0 <= bowMinDistance && bowMinDistance <= bowMaxDistance
                && closePenaltyScale >= 0 && proximityFadeIterations > 0
                && proximityFloor >= 0 && proximityFloor <= 1)) {
                throw new IllegalArgumentException("Invalid distance band or proximity schedule");
            }
        }

        public RewardValues() {
            this(
                -0.00025f,
                -0.08f,
                0.16f,
                0.08f,
                0.05f,
                0.0f,
                0.0f, // 0.05f,
                0.004f,
                0.0f, // 0.8f
                -5.0f,
                6.0f,
                -1.0f,
                0.0f,
                0.0f,
                1.5f,
                3.0f,
                8.0f,
                12.0f,
                0.5f,
                1000.0f,
                0.0f,
                2.0f
            );
        }

        public RewardValues(Map<Object, Object> map) {
            this(
                value(map, "timePenalty", DEFAULTS.timePenalty),
                value(map, "damageTaken", DEFAULTS.damageTaken),
                value(map, "swordDamageDealt", value(map, "damageDealt", DEFAULTS.swordDamageDealt)),
                value(map, "bowDamageDealt", value(map, "damageDealt", DEFAULTS.bowDamageDealt)),
                value(map, "damageBlocked", DEFAULTS.damageBlocked),
                value(map, "bowFullyCharged", DEFAULTS.bowFullyCharged),
                value(map, "arrowFired", DEFAULTS.arrowFired),
                value(map, "lookingAtTarget", DEFAULTS.lookingAtTarget),
                value(map, "hittingWithArrow", DEFAULTS.hittingWithArrow),
                value(map, "loss", DEFAULTS.loss),
                value(map, "win", DEFAULTS.win),
                value(map, "draw", DEFAULTS.draw),
                value(map, "proximity", DEFAULTS.proximity),
                value(map, "deltaDistance", value(map, "delta_distance", DEFAULTS.deltaDistance)),
                value(map, "swordMinDistance", DEFAULTS.swordMinDistance),
                value(map, "swordMaxDistance", DEFAULTS.swordMaxDistance),
                value(map, "bowMinDistance", DEFAULTS.bowMinDistance),
                value(map, "bowMaxDistance", DEFAULTS.bowMaxDistance),
                value(map, "closePenaltyScale", DEFAULTS.closePenaltyScale),
                value(map, "proximityFadeIterations", DEFAULTS.proximityFadeIterations),
                value(map, "proximityFloor", DEFAULTS.proximityFloor),
                value(map, "remainingHealthBonus", DEFAULTS.remainingHealthBonus)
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

        public float distanceReward(float distance, int slot) {
            float min = slot == 1 ? bowMinDistance : swordMinDistance;
            float max = slot == 1 ? bowMaxDistance : swordMaxDistance;
            return proximity * (closePenaltyScale * Math.max(0, min - distance) + Math.max(0, distance - max));
        }

        public float proximityFade(int iteration) {
            return (float) Curriculum.interpolate(iteration, 0, proximityFadeIterations, 1, proximityFloor);
        }

        public Map<String, Float> toMap() {
            Map<String, Float> values = new LinkedHashMap<>();
            values.put("timePenalty", timePenalty);
            values.put("damageTaken", damageTaken);
            values.put("swordDamageDealt", swordDamageDealt);
            values.put("bowDamageDealt", bowDamageDealt);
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
            values.put("swordMinDistance", swordMinDistance);
            values.put("swordMaxDistance", swordMaxDistance);
            values.put("bowMinDistance", bowMinDistance);
            values.put("bowMaxDistance", bowMaxDistance);
            values.put("closePenaltyScale", closePenaltyScale);
            values.put("proximityFadeIterations", proximityFadeIterations);
            values.put("proximityFloor", proximityFloor);
            values.put("remainingHealthBonus", remainingHealthBonus);
            return values;
        }
    }
}
