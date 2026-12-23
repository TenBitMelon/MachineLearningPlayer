package com.tenbitmelon.machinelearningplayer.agent;

import net.minecraft.commands.arguments.EntityAnchorArgument;
import net.minecraft.core.BlockPos;
import net.minecraft.core.Direction;
import net.minecraft.network.protocol.game.ClientboundSetHeldSlotPacket;
import net.minecraft.network.protocol.game.ServerboundPlayerActionPacket;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.util.Prediction;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.InteractionResult;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.animal.equine.AbstractHorse;
import net.minecraft.world.entity.animal.equine.SkeletonHorse;
import net.minecraft.world.entity.decoration.ItemFrame;
import net.minecraft.world.entity.player.Inventory;
import net.minecraft.world.entity.vehicle.boat.Boat;
import net.minecraft.world.entity.vehicle.minecart.Minecart;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.item.component.SwingAnimation;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.*;

import java.util.EnumMap;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

public class EntityPlayerActionPack {
    private final Agent player;

    private final Map<ActionType, Action> actions = new EnumMap<>(ActionType.class);

    public boolean sneaking;
    public boolean sprinting;
    public float forward;
    public float strafing;

    public BlockPos currentBlock;
    public int blockHitDelay;
    public boolean isHittingBlock;
    public float curBlockDamageMP;
    public int itemUseCooldown;

    public EntityPlayerActionPack(Agent playerIn) {
        player = playerIn;
        stopAll();
    }

    static HitResult getTarget(Agent player) {
        double reach = player.gameMode.isCreative() ? 5 : 4.5f;
        return Tracer.rayTrace(player, 1, reach, false);
    }

    public void copyFrom(EntityPlayerActionPack other) {
        actions.putAll(other.actions);
        currentBlock = other.currentBlock;
        blockHitDelay = other.blockHitDelay;
        isHittingBlock = other.isHittingBlock;
        curBlockDamageMP = other.curBlockDamageMP;

        sneaking = other.sneaking;
        sprinting = other.sprinting;
        forward = other.forward;
        strafing = other.strafing;

        itemUseCooldown = other.itemUseCooldown;
    }

    public EntityPlayerActionPack start(ActionType type, Action action) {
        Action previous = actions.remove(type);
        if (previous != null) type.stop(player, previous);
        if (action != null) {
            actions.put(type, action);
            type.start(player, action); // noop
        }
        return this;
    }

    public boolean hasAction(ActionType type) {
        return actions.containsKey(type);
    }

    public boolean isContinuousUseActive() {
        Action action = actions.get(ActionType.USE);
        return action != null && !action.done && action.isContinuous;
    }

    public EntityPlayerActionPack setSneaking(boolean doSneak) {
        sneaking = doSneak;
        player.setShiftKeyDown(doSneak);
        if (doSneak && player.isSprinting())
            setSprinting(false);
        return this;
    }

    public EntityPlayerActionPack setSprinting(boolean doSprint) {
        sprinting = doSprint;
        player.setSprinting(doSprint);
        if (doSprint && player.isShiftKeyDown())
            setSneaking(false);
        return this;
    }

    public EntityPlayerActionPack setForward(float value) {
        // LOGGER.debug("Setting forward to {}", value);
        forward = value;
        return this;
    }

    public EntityPlayerActionPack setStrafing(float value) {
        // LOGGER.debug("Setting strafing to {}", value);
        strafing = value;
        return this;
    }

    public EntityPlayerActionPack look(Direction direction) {
        return switch (direction) {
            case NORTH -> look(180, 0);
            case SOUTH -> look(0, 0);
            case EAST -> look(-90, 0);
            case WEST -> look(90, 0);
            case UP -> look(player.getYRot(), -90);
            case DOWN -> look(player.getYRot(), 90);
        };
    }

    public EntityPlayerActionPack look(Vec2 rotation) {
        return look(rotation.x, rotation.y);
    }

    public EntityPlayerActionPack look(float yaw, float pitch) {
        player.setYRot(yaw % 360); // setYaw
        player.setXRot(Math.clamp(pitch, -90, 90)); // setPitch
        // maybe player.moveTo(player.getX(), player.getY(), player.getZ(), yaw, Math.clamp(pitch,-90.0F, 90.0F));
        return this;
    }

    public EntityPlayerActionPack lookAt(Vec3 position) {
        player.lookAt(EntityAnchorArgument.Anchor.EYES, position);
        return this;
    }

    public EntityPlayerActionPack turn(float yaw, float pitch) {
        return look(player.getYRot() + yaw, player.getXRot() + pitch);
    }

    public EntityPlayerActionPack turn(Vec2 rotation) {
        return turn(rotation.x, rotation.y);
    }

    public EntityPlayerActionPack stopMovement() {
        setSneaking(false);
        setSprinting(false);
        forward = 0.0F;
        strafing = 0.0F;
        return this;
    }

    public EntityPlayerActionPack stopAll() {
        Map<ActionType, Action> stoppedActions = new EnumMap<>(actions);
        actions.clear();
        stopMovement();
        stoppedActions.forEach((type, action) -> type.stop(player, action));
        return this;
    }

    public EntityPlayerActionPack stop(ActionType type) {
        Action previous = actions.remove(type);
        if (previous != null) type.stop(player, previous);
        return this;
    }

    public EntityPlayerActionPack stopAllButUse() {
        for (ActionType type : actions.keySet()) {
            if (type != ActionType.USE) {
                Action previous = actions.get(type);
                if (previous != null) type.stop(player, previous);
            }
        }
        actions.entrySet().removeIf(e -> e.getKey() != ActionType.USE);
        return stopMovement();
    }

    public EntityPlayerActionPack mount(boolean onlyRideables) {
        // test what happens
        List<Entity> entities;
        if (onlyRideables) {
            entities = player.level().getEntities(player, player.getBoundingBox().inflate(3.0D, 1.0D, 3.0D),
                e -> e instanceof Minecart || e instanceof Boat || e instanceof AbstractHorse);
        } else {
            entities = player.level().getEntities(player, player.getBoundingBox().inflate(3.0D, 1.0D, 3.0D));
        }
        if (entities.isEmpty())
            return this;
        Entity closest = null;
        double distance = Double.POSITIVE_INFINITY;
        Entity currentVehicle = player.getVehicle();
        for (Entity e : entities) {
            if (e == player || (currentVehicle == e))
                continue;
            double dd = player.distanceToSqr(e);
            if (dd < distance) {
                distance = dd;
                closest = e;
            }
        }
        if (closest == null) return this;
        if (closest instanceof AbstractHorse && onlyRideables)
            ((AbstractHorse) closest).mobInteract(player, InteractionHand.MAIN_HAND);
        else
            player.startRiding(closest, true, true);
        return this;
    }

    public EntityPlayerActionPack dismount() {
        player.stopRiding();
        return this;
    }

    public void onUpdate() {
        Map<ActionType, Boolean> actionAttempts = new HashMap<>();
        actions.values().removeIf(e -> e.done);
        // Event handlers can stop or replace actions while they are being executed.
        Map<ActionType, Action> pendingActions = new EnumMap<>(actions);
        for (Map.Entry<ActionType, Action> e : pendingActions.entrySet()) {
            ActionType type = e.getKey();
            Action action = e.getValue();
            if (actions.get(type) != action) continue;
            // skipping attack if use was successful
            if (!(actionAttempts.getOrDefault(ActionType.USE, false) && type == ActionType.ATTACK)) {
                Boolean actionStatus = action.tick(this, type);
                if (actionStatus != null)
                    actionAttempts.put(type, actionStatus);
            }
            // optionally retrying use after successful attack and unsuccessful use
            if (type == ActionType.ATTACK
                && actionAttempts.getOrDefault(ActionType.ATTACK, false)
                && !actionAttempts.getOrDefault(ActionType.USE, true)) {
                // according to MinecraftClient.handleInputEvents
                Action using = actions.get(ActionType.USE);
                if (using != null && using == pendingActions.get(ActionType.USE)) {
                    using.retry(this, ActionType.USE);
                }
            }
        }
        float vel = sneaking ? 0.3F : 1.0F;
        player.zza = forward * vel;
        player.xxa = strafing * vel;
    }

    private void dropItemFromSlot(int slot, boolean dropAll) {
        Inventory inv = player.getInventory(); // getInventory;
        if (!inv.getItem(slot).isEmpty()) {
            player.drop(inv.removeItem(slot,
                dropAll ? inv.getItem(slot).getCount() : 1
            ), false, Prediction.SERVER_ONLY); // scatter, keep owner
        }
    }

    public void drop(int selectedSlot, boolean dropAll) {
        Inventory inv = player.getInventory(); // getInventory;
        if (selectedSlot == -2) // all
        {
            for (int i = inv.getContainerSize(); i >= 0; i--)
                dropItemFromSlot(i, dropAll);
        } else // one slot
        {
            if (selectedSlot == -1)
                selectedSlot = inv.getSelectedSlot();
            dropItemFromSlot(selectedSlot, dropAll);
        }
    }

    public void setSlot(int slot) {
        player.getInventory().setSelectedSlot(slot - 1);
        player.connection.send(new ClientboundSetHeldSlotPacket(slot - 1));
    }

    public void setVelocity(double xa, double ya, double za) {
        player.setDeltaMovement(new Vec3(xa, ya, za));
    }

    @Override
    public String toString() {
        return "EntityPlayerActionPack{" +
            "sneaking=" + sneaking +
            ", sprinting=" + sprinting +
            ", forward=" + forward +
            ", strafing=" + strafing +
            ", currentBlock=" + currentBlock +
            ", blockHitDelay=" + blockHitDelay +
            ", isHittingBlock=" + isHittingBlock +
            ", curBlockDamageMP=" + curBlockDamageMP +
            ", itemUseCooldown=" + itemUseCooldown +
            '}';
    }

    public enum ActionType {
        USE(true) {
            @Override
            boolean execute(Agent player, Action action) {
                EntityPlayerActionPack ap = player.getActionPack();
                if (ap.itemUseCooldown > 0) {
                    ap.itemUseCooldown--;
                    return true;
                }
                if (player.isUsingItem()) {
                    return true;
                }
                HitResult hit = getTarget(player);
                for (InteractionHand hand : InteractionHand.values()) {
                    switch (hit.getType()) {
                        case BLOCK: {
                            player.resetLastActionTime();
                            ServerLevel world = player.level();
                            BlockHitResult blockHit = (BlockHitResult) hit;
                            BlockPos pos = blockHit.getBlockPos();
                            Direction side = blockHit.getDirection();
                            if (pos.getY() < player.level().getMaxY() - (side == Direction.UP ? 1 : 0) && world.mayInteract(player, pos)) {
                                InteractionResult result = player.gameMode.useItemOn(player, world, player.getItemInHand(hand), hand, blockHit);
                                if (result instanceof InteractionResult.Success success) {
                                    if (success.swingSource() == InteractionResult.SwingSource.SERVER_ONLY)
                                        player.swing(hand, SwingAnimation.DEFAULT, true);
                                    ap.itemUseCooldown = 3;
                                    return true;
                                }
                            }
                            break;
                        }
                        case ENTITY: {
                            player.resetLastActionTime();
                            EntityHitResult entityHit = (EntityHitResult) hit;
                            Entity entity = entityHit.getEntity();
                            ItemStack handItem = player.getItemInHand(hand);
                            boolean handWasEmpty = handItem.isEmpty();
                            boolean itemFrameEmpty = (entity instanceof ItemFrame) && ((ItemFrame) entity).getItem().isEmpty();
                            // client always consumes action with food on a horse, unless it's a skeleton horse.
                            boolean isFeedingHorse = entity instanceof AbstractHorse horse
                                && horse.isAlive()
                                && horse.isFood(handItem)
                                && !(horse instanceof SkeletonHorse);
                            Vec3 relativeHitPos = entityHit.getLocation().subtract(entity.getX(), entity.getY(), entity.getZ());
                            // fix for SS itemframe always returns CONSUME even if no action is performed
                            InteractionResult interactionResult = player.interactOn(entity, hand, relativeHitPos);
                            if (interactionResult == InteractionResult.FAIL) return true;
                            if ((interactionResult.consumesAction() && !(handWasEmpty && itemFrameEmpty))
                                || isFeedingHorse) {
                                ap.itemUseCooldown = 3;
                                return true;
                            }
                            break;
                        }
                    }
                    ItemStack handItem = player.getItemInHand(hand);
                    if (player.gameMode.useItem(player, player.level(), handItem, hand).consumesAction()) {
                        ap.itemUseCooldown = 3;
                        return true;
                    }
                }
                return false;
            }

            @Override
            void inactiveTick(Agent player, Action action) {
                EntityPlayerActionPack ap = player.getActionPack();
                ap.itemUseCooldown = 0;
                if (player.isUsingItem()) {
                    player.releaseUsingItem();
                }
            }
        },
        ATTACK(true) {
            @Override
            boolean execute(Agent player, Action action) {
                HitResult hit = getTarget(player);
                switch (hit.getType()) {
                    case ENTITY: {
                        EntityHitResult entityHit = (EntityHitResult) hit;
                        if (!action.isContinuous) {
                            player.attack(entityHit.getEntity());
                            player.swing(InteractionHand.MAIN_HAND, SwingAnimation.DEFAULT, true);
                        }
                        player.resetAttackStrengthTicker();
                        player.resetLastActionTime();
                        return true;
                    }
                    case BLOCK: {
                        EntityPlayerActionPack ap = player.getActionPack();
                        if (ap.blockHitDelay > 0) {
                            ap.blockHitDelay--;
                            return false;
                        }
                        BlockHitResult blockHit = (BlockHitResult) hit;
                        BlockPos pos = blockHit.getBlockPos();
                        Direction side = blockHit.getDirection();
                        if (player.blockActionRestricted(player.level(), pos, player.gameMode.getGameModeForPlayer()))
                            return false;
                        if (ap.currentBlock != null && player.level().getBlockState(ap.currentBlock).isAir()) {
                            ap.currentBlock = null;
                            return false;
                        }
                        BlockState state = player.level().getBlockState(pos);
                        boolean blockBroken = false;
                        if (player.gameMode.getGameModeForPlayer().isCreative()) {
                            player.gameMode.handleBlockBreakAction(pos, ServerboundPlayerActionPacket.Action.START_DESTROY_BLOCK, side, player.level().getMaxY(), -1);
                            ap.blockHitDelay = 5;
                            blockBroken = true;
                        } else if (ap.currentBlock == null || !ap.currentBlock.equals(pos)) {
                            if (ap.currentBlock != null) {
                                player.gameMode.handleBlockBreakAction(ap.currentBlock, ServerboundPlayerActionPacket.Action.ABORT_DESTROY_BLOCK, side, player.level().getMaxY(), -1);
                            }
                            player.gameMode.handleBlockBreakAction(pos, ServerboundPlayerActionPacket.Action.START_DESTROY_BLOCK, side, player.level().getMaxY(), -1);
                            boolean notAir = !state.isAir();
                            if (notAir && ap.curBlockDamageMP == 0) {
                                state.attack(player.level(), pos, player);
                            }
                            if (notAir && state.getDestroyProgress(player, player.level(), pos) >= 1) {
                                ap.currentBlock = null;
                                // instamine??
                                blockBroken = true;
                            } else {
                                ap.currentBlock = pos;
                                ap.curBlockDamageMP = 0;
                            }
                        } else {
                            ap.curBlockDamageMP += state.getDestroyProgress(player, player.level(), pos);
                            if (ap.curBlockDamageMP >= 1) {
                                player.gameMode.handleBlockBreakAction(pos, ServerboundPlayerActionPacket.Action.STOP_DESTROY_BLOCK, side, player.level().getMaxY(), -1);
                                ap.currentBlock = null;
                                ap.blockHitDelay = 5;
                                blockBroken = true;
                            }
                            player.level().destroyBlockProgress(-1, pos, (int) (ap.curBlockDamageMP * 10));

                        }
                        player.resetLastActionTime();
                        player.swing(InteractionHand.MAIN_HAND, SwingAnimation.DEFAULT, true);
                        return blockBroken;
                    }
                }
                return false;
            }

            @Override
            void inactiveTick(Agent player, Action action) {
                EntityPlayerActionPack ap = player.getActionPack();
                if (ap.currentBlock == null) return;
                player.level().destroyBlockProgress(-1, ap.currentBlock, -1);
                player.gameMode.handleBlockBreakAction(ap.currentBlock, ServerboundPlayerActionPacket.Action.ABORT_DESTROY_BLOCK, Direction.DOWN, player.level().getMaxY(), -1);
                ap.currentBlock = null;
            }
        },
        JUMP(true) {
            @Override
            boolean execute(Agent player, Action action) {
                if (action.limit == 1) {
                    if (player.onGround()) player.jumpFromGround();
                    else if (!player.onClimbable()) {
                        player.tryToStartFallFlying();
                    }
                } else {
                    player.setJumping(true);
                }
                return false;
            }

            @Override
            void inactiveTick(Agent player, Action action) {
                player.setJumping(false);
            }
        },
        DROP_ITEM(true) {
            @Override
            boolean execute(Agent player, Action action) {
                player.resetLastActionTime();
                player.drop(false); // dropSelectedItem
                return false;
            }
        },
        DROP_STACK(true) {
            @Override
            boolean execute(Agent player, Action action) {
                player.resetLastActionTime();
                player.drop(true); // dropSelectedItem
                return false;
            }
        },
        SWAP_HANDS(true) {
            @Override
            boolean execute(Agent player, Action action) {
                player.resetLastActionTime();
                ItemStack itemStack_1 = player.getItemInHand(InteractionHand.OFF_HAND);
                player.setItemInHand(InteractionHand.OFF_HAND, player.getItemInHand(InteractionHand.MAIN_HAND));
                player.setItemInHand(InteractionHand.MAIN_HAND, itemStack_1);
                return false;
            }
        };

        public final boolean preventSpectator;

        ActionType(boolean preventSpectator) {
            this.preventSpectator = preventSpectator;
        }

        void start(Agent player, Action action) {}

        abstract boolean execute(Agent player, Action action);

        void inactiveTick(Agent player, Action action) {}

        void stop(Agent player, Action action) {
            inactiveTick(player, action);
        }
    }

    public static class Action {
        public final int limit;
        public final int interval;
        public final int offset;
        private final boolean isContinuous;
        public boolean done = false;
        private int count;
        private int next;

        private Action(int limit, int interval, int offset, boolean continuous) {
            this.limit = limit;
            this.interval = interval;
            this.offset = offset;
            next = interval + offset;
            isContinuous = continuous;
        }

        public static Action once() {
            return new Action(1, 1, 0, false);
        }

        public static Action continuous() {
            return new Action(-1, 1, 0, true);
        }

        public static Action interval(int interval) {
            return new Action(-1, interval, 0, false);
        }

        public static Action interval(int interval, int offset) {
            return new Action(-1, interval, offset, false);
        }

        @Override
        public String toString() {
            return "Action{" +
                "limit=" + limit +
                ", interval=" + interval +
                ", offset=" + offset +
                ", isContinuous=" + isContinuous +
                ", done=" + done +
                ", count=" + count +
                ", next=" + next +
                '}';
        }

        Boolean tick(EntityPlayerActionPack actionPack, ActionType type) {
            next--;
            Boolean cancel = null;
            if (next <= 0) {
                if (interval == 1 && !isContinuous) {
                    // need to allow entity to tick, otherwise won't have effect (bow)
                    // actions are 20 tps, so need to clear status mid tick, allowing entities process it till next time
                    if (!type.preventSpectator || !actionPack.player.isSpectator()) {
                        type.inactiveTick(actionPack.player, this);
                    }
                }

                if (actionPack.actions.get(type) != this) return cancel;
                if (!type.preventSpectator || !actionPack.player.isSpectator()) {
                    cancel = type.execute(actionPack.player, this);
                }
                if (actionPack.actions.get(type) != this) return cancel;
                count++;
                if (count == limit) {
                    type.stop(actionPack.player, null);
                    done = true;
                    return cancel;
                }
                next = interval;
            } else {
                if (!type.preventSpectator || !actionPack.player.isSpectator()) {
                    type.inactiveTick(actionPack.player, this);
                }
            }
            return cancel;
        }

        void retry(EntityPlayerActionPack actionPack, ActionType type) {
            // assuming action run but was unsuccesful that tick, but opportunity emerged to retry it, lets retry it.
            if (!type.preventSpectator || !actionPack.player.isSpectator()) {
                type.execute(actionPack.player, this);
            }
            if (actionPack.actions.get(type) != this) return;
            count++;
            if (count == limit) {
                type.stop(actionPack.player, null);
                done = true;
            }
        }
    }
}