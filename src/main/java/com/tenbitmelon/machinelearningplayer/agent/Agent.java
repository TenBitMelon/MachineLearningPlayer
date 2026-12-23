package com.tenbitmelon.machinelearningplayer.agent;

import com.mojang.authlib.GameProfile;
import com.tenbitmelon.machinelearningplayer.debugger.Debugger;
import com.tenbitmelon.machinelearningplayer.debugger.ui.ControlsWindow;
import com.tenbitmelon.machinelearningplayer.debugger.ui.controls.Control;
import com.tenbitmelon.machinelearningplayer.debugger.ui.controls.TextControl;
import com.tenbitmelon.machinelearningplayer.debugger.ui.controls.VariableControl;
import com.tenbitmelon.machinelearningplayer.environment.Action;
import com.tenbitmelon.machinelearningplayer.environment.Observation;
import com.tenbitmelon.machinelearningplayer.models.EvaluationManager;
import com.tenbitmelon.machinelearningplayer.models.TrainingManager;
import net.kyori.adventure.text.Component;
import net.kyori.adventure.text.TextComponent;
import net.kyori.adventure.text.format.TextColor;
import net.minecraft.core.BlockPos;
import net.minecraft.core.UUIDUtil;
import net.minecraft.network.DisconnectionDetails;
import net.minecraft.network.protocol.PacketFlow;
import net.minecraft.network.protocol.game.ClientboundEntityPositionSyncPacket;
import net.minecraft.network.protocol.game.ClientboundRotateHeadPacket;
import net.minecraft.network.protocol.game.ServerboundClientCommandPacket;
import net.minecraft.server.MinecraftServer;
import net.minecraft.server.TickTask;
import net.minecraft.server.level.ClientInformation;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.server.network.CommonListenerCookie;
import net.minecraft.server.players.GameProfileCache;
import net.minecraft.world.damagesource.DamageSource;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.EquipmentSlot;
import net.minecraft.world.entity.ai.attributes.Attributes;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.entity.projectile.AbstractArrow;
import net.minecraft.world.item.ItemStack;
import net.minecraft.world.level.GameType;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.portal.TeleportTransition;
import net.minecraft.world.phys.Vec3;
import org.bukkit.Location;
import org.bukkit.craftbukkit.CraftWorld;
import org.bukkit.event.player.PlayerGameModeChangeEvent;
import org.joml.Vector3d;

import java.util.*;
import java.util.concurrent.CompletableFuture;

import static com.tenbitmelon.machinelearningplayer.MachineLearningPlayer.WORLD;
import static com.tenbitmelon.machinelearningplayer.util.Utils.formatFloatArray;
import static com.tenbitmelon.machinelearningplayer.util.Utils.formatHeightArray;

public class Agent extends ServerPlayer {

    public static int agentCount = 0;
    public final EntityPlayerActionPack actionPack = new EntityPlayerActionPack(this);
    final ControlsWindow debugWindow = Debugger.isEnabled() ? new ControlsWindow() : null;
    private final HashMap<String, TextControl> observationSectionControls = new HashMap<>();
    private final TextColor nameColor = nameColor(agentCount++);
    private boolean ready = false;
    private float damageBlockedThisTick;
    private String evaluationAlias;

    public Agent(MinecraftServer server, ServerLevel level, GameProfile gameProfile, ClientInformation clientInformation) {
        super(server, level, gameProfile, clientInformation);

        if (debugWindow != null) {
            debugWindow.addControl(new VariableControl(Component.text("Agent"), this::displayLabel));
            debugWindow.addControl(new VariableControl(Component.text("Ready"), () -> ready));
            debugWindow.addControl(new VariableControl(Component.text("Sneaking"), () -> actionPack.sneaking ? "Yes" : "No"));
            debugWindow.addControl(new VariableControl(Component.text("Sprinting"), () -> actionPack.sprinting ? "Yes" : "No"));
            debugWindow.addControl(new VariableControl(Component.text("Forward"), () -> actionPack.forward));
            debugWindow.addControl(new VariableControl(Component.text("Strafing"), () -> actionPack.strafing));
            debugWindow.addControl(new VariableControl(Component.text("Jumping"), () -> actionPack.hasAction(EntityPlayerActionPack.ActionType.JUMP) ? "Yes" : "No"));
            debugWindow.addControl(new VariableControl(Component.text("P Jump"), () -> this.jumping ? "Yes" : "No"));
            debugWindow.addControl(new TextControl(""));
        }

        this.persist = false;
    }

    private static TextColor nameColor(int index) {
        int rgb = 0x846d + index * 0x1d68a3;
        return TextColor.color(128 + (rgb & 127), 128 + ((rgb >>> 7) & 127), 128 + ((rgb >>> 14) & 127));
    }

    public static CompletableFuture<Agent> spawn(MinecraftServer server, Location location) {
        CompletableFuture<Agent> agentFuture = new CompletableFuture<>();

        String username = UUID.randomUUID().toString().substring(0, 3) + agentCount;
        // -- Stolen from Carpet Mod: https://github.com/gnembon/fabric-carpet --

        ServerLevel worldIn = server.overworld();
        GameProfileCache.setUsesAuthentication(false);
        GameProfile gameprofile = null;
        try {
            // gameprofile = server.getProfileCache().get(username).orElse(null); // findByName  .orElse(null)
        } finally {
            GameProfileCache.setUsesAuthentication(server.isDedicatedServer() && server.usesAuthentication());
        }
        if (gameprofile == null) {
            gameprofile = new GameProfile(UUIDUtil.createOfflinePlayerUUID(username), username);
        }
        GameProfile finalGP = gameprofile;
        String name = gameprofile.getName();

        // SkullBlockEntity.fetchGameProfile(name).whenCompleteAsync((p, t) -> {
        //     if (t != null) {
        //         agentFuture.completeExceptionally(t);
        //         return;
        //     }

        GameProfile current = finalGP;
        // if (p.isPresent()) {
        //     current = p.get();
        // }

        Agent instance = new Agent(server, worldIn, current, ClientInformation.createDefault());
        instance.snapTo(location.getX(), location.getY(), location.getZ(), 0.0f, 0.0f);
        server.getPlayerList().placeNewPlayer(new FakeClientConnection(PacketFlow.SERVERBOUND, instance), instance, new CommonListenerCookie(current, 0, instance.clientInformation(), false));
        instance.snapTo(location.getX(), location.getY(), location.getZ(), 0.0f, 0.0f);
        instance.teleportTo(worldIn, location.getX(), location.getY(), location.getZ(), Set.of(), 0.0f, 0.0f, true);
        instance.setEvaluationAlias(null);
        instance.setHealth(20.0F);
        instance.unsetRemoved();
        instance.getAttribute(Attributes.STEP_HEIGHT).setBaseValue(0.6F);
        instance.gameMode.changeGameModeForPlayer(GameType.SURVIVAL, PlayerGameModeChangeEvent.Cause.PLUGIN, null);
        server.getPlayerList().broadcastAll(new ClientboundRotateHeadPacket(instance, (byte) (instance.yHeadRot * 256 / 360)));
        server.getPlayerList().broadcastAll(ClientboundEntityPositionSyncPacket.of(instance));
        instance.entityData.set(DATA_PLAYER_MODE_CUSTOMISATION, (byte) 0x7f); // show all model layers (incl. capes)
        // instance.debugWindow.setAnchor(Bukkit.getEntity(instance.getUUID()));
        if (instance.debugWindow != null)
            instance.debugWindow.setPosition(new Vector3d(instance.getX(), instance.getY() + 3, instance.getZ()));

        instance.ready = true;

        agentFuture.complete(instance);
        // }, server);

        return agentFuture;
    }

    public Component displayLabel() {
        String suffix = evaluationAlias == null ? "" : " (" + evaluationAlias + ")";
        return Component.text(getGameProfile().getName() + suffix, nameColor);
    }

    public void setEvaluationAlias(String alias) {
        evaluationAlias = alias;
        getBukkitEntity().displayName(displayLabel());
        getBukkitEntity().playerListName(displayLabel());
    }

    private void addDisplayLine(String name, String value) {
        addDisplayLine(Component.text(name), Component.text(value));
    }

    private void addDisplayLine(TextComponent name, TextComponent value) {
        observationSectionControls.computeIfAbsent(name.toString(), key -> {
            TextControl textControl = new TextControl(name, value);
            debugWindow.addControl(textControl);
            return textControl;
        }).setValue(value);
    }

    public void displayObservation(Observation observation) {
        if (debugWindow == null || !Debugger.isEnabled()) return;

        addDisplayLine("Pitch", formatFloatArray(observation.pitch()));
        addDisplayLine("Sprinting", formatFloatArray(observation.sprinting()));
        addDisplayLine("Sneaking", formatFloatArray(observation.sneaking()));
        addDisplayLine("On Ground", formatFloatArray(observation.onGround()));
        addDisplayLine("Observed Health", formatFloatArray(observation.health()));
        addDisplayLine("Invulnerability", formatFloatArray(observation.invulnerability()));
        addDisplayLine("Velocity Vec", formatFloatArray(observation.velocityVec()));
        addDisplayLine("Attack Cooldown", formatFloatArray(observation.attackCooldown()));
        addDisplayLine("Shield Cooldown", formatFloatArray(observation.shieldCooldown()));
        addDisplayLine("Opponent Shield Using", formatFloatArray(observation.opponentShieldUsing()));
        addDisplayLine("Use Duration", formatFloatArray(observation.useDuration()));
        addDisplayLine("Health", this.getHealth() + "/" + this.getMaxHealth());
        // addDisplayLine("Opp Vec", formatFloatArray(observation.opponentDirectionVec()));
        // addDisplayLine("Opp Distance", formatFloatArray(observation.opponentDistance()));
        // addDisplayLine("Opp Velocity", formatFloatArray(observation.opponentVelocityVec()));
        // addDisplayLine("Opp Look Dir", formatFloatArray(observation.opponentLookDirectionVec()));
        // addDisplayLine("Opp Slot", formatFloatArray(observation.opponentSlot()));
        // addDisplayLine("Opp Sprinting", formatFloatArray(observation.opponentSprinting()));
        // addDisplayLine("Opp Sneaking", formatFloatArray(observation.opponentSneaking()));
        // addDisplayLine("Opp On Ground", formatFloatArray(observation.opponentOnGround()));
        // addDisplayLine("Opp Invulnerabi", formatFloatArray(observation.opponentInvulnerability()));

        // todo make like image
        float[] heightMap = observation.localHeightMap();
        addDisplayLine("Heightmap", "");
        for (int row = 0; row < 7; row++) {
            addDisplayLine(Component.text(row), formatHeightArray(Arrays.copyOfRange(heightMap, row * 7, (row + 1) * 7)));
        }

        Action previousAction = new Action(observation.previousAction(), 0);
        addDisplayLine("Prev Forward Move", String.valueOf(previousAction.forwardMoveKey()));
        addDisplayLine("Prev Strafe Move", String.valueOf(previousAction.strafeMoveKey()));
        addDisplayLine("Prev Sprint/Sneak", String.valueOf(previousAction.sprintingSneaking()));
        addDisplayLine("Prev Attack/Use", String.valueOf(previousAction.attackUseItem()));
        addDisplayLine("Prev Jump", String.valueOf(previousAction.jumping()));
        addDisplayLine("Prev Slot", String.valueOf(previousAction.slotChange()));
        addDisplayLine("Prev Look Change", formatFloatArray(new float[]{previousAction.lookChange().x, previousAction.lookChange().y}));
    }

    public boolean isReady() {
        return ready;
    }


    @Override
    public void onEquipItem(final EquipmentSlot slot, final ItemStack previous, final ItemStack stack) {
        if (!isUsingItem()) super.onEquipItem(slot, previous, stack);
    }

    public void kill(net.minecraft.network.chat.Component reason) {
        shakeOff();

        this.getServer().schedule(new TickTask(this.getServer().getTickCount(), () -> {
            this.connection.onDisconnect(new DisconnectionDetails(reason));
        }));
    }

    @Override
    public void tick() {
        if (!(TrainingManager.runTraining || EvaluationManager.runEvaluation)) return;

        // LOGGER.info("Agent {} tick", this.getName().getString()); // AGENTS GET TICKED BEFORE the loop tick
        actionPack.onUpdate();
        if (this.getServer().getTickCount() % 10 == 0) {
            this.connection.resetPosition();
            this.serverLevel().getChunkSource().move(this);
        }
        try {
            super.tick();
            this.doTick();
        } catch (NullPointerException ignored) {
            // happens with that paper port thingy - not sure what that would fix, but hey
            // the game not gonna crash violently.
        }

        if (debugWindow != null) debugWindow.refresh();
    }

    private void shakeOff() {
        if (getVehicle() instanceof Player) stopRiding();
        for (Entity passenger : getIndirectPassengers()) {
            if (passenger instanceof Player) passenger.stopRiding();
        }
    }

    @Override
    public void die(DamageSource cause) {
        super.die(cause);

        setHealth(0.0f);
    }

    @Override
    public String getIpAddress() {
        return "127.0.0.1";
    }

    @Override
    public boolean allowsListing() {
        return true;
    }

    @Override
    protected void checkFallDamage(double y, boolean onGround, BlockState state, BlockPos pos) {
        doCheckFallDamage(0.0, y, 0.0, onGround);
    }

    @Override
    public boolean hurtServer(ServerLevel level, DamageSource damageSource, float amount) {
        if (!(damageSource.getDirectEntity() instanceof AbstractArrow)) {
            return super.hurtServer(level, damageSource, amount);
        }

        Vec3 movementBeforeHit = getDeltaMovement();
        boolean impulseBeforeHit = hasImpulse;
        float blockedBeforeHit = damageBlockedThisTick;
        boolean hurt = super.hurtServer(level, damageSource, amount);
        if (!hurt && damageBlockedThisTick > blockedBeforeHit) {
            // Blocked arrows can still change server velocity without sending client knockback.
            // Agents simulate movement on the server, so discard that push but keep existing motion.
            setDeltaMovement(movementBeforeHit);
            hasImpulse = impulseBeforeHit;
        }
        return hurt;
    }

    @Override
    public void blockingItemEffects(ServerLevel level, DamageSource damageSource, float f) {
        super.blockingItemEffects(level, damageSource, f);
        this.damageBlockedThisTick += f;
    }

    public float damageBlocked() {
        float damageBlockedThisTick1 = damageBlockedThisTick;
        damageBlockedThisTick = 0.0f;
        return damageBlockedThisTick1;
    }

    @Override
    public ServerPlayer teleport(TeleportTransition serverLevel) {
        super.teleport(serverLevel);
        if (wonGame) {
            ServerboundClientCommandPacket p = new ServerboundClientCommandPacket(ServerboundClientCommandPacket.Action.PERFORM_RESPAWN);
            connection.handleClientCommand(p);
        }

        // If above branch was taken, *this* has been removed and replaced, the new instance has been set
        // on 'our' connection (which is now theirs, but we still have a ref).
        if (connection.player.isChangingDimension()) {
            connection.player.hasChangedDimension();
        }
        return connection.player;
    }

    public EntityPlayerActionPack getActionPack() {
        return this.actionPack;
    }

    public void reset(Vec3 location, double yawDeviation) {
        this.connection.handleClientCommand(new ServerboundClientCommandPacket(ServerboundClientCommandPacket.Action.PERFORM_RESPAWN));
        this.reset();
        this.actionPack.stopAll();
        this.invulnerableTime = 0;

        float yRot = (float) ((Math.random() - 0.5f) * yawDeviation); // Yaw
        float xRot = (float) (Math.random() * 180.0f - 90.0f); // Pitch
        // float xRot = 0.0f;
        // float yRot = 0.0f;
        this.teleportTo(((CraftWorld) WORLD).getHandle(), location.x(), location.y(), location.z(), Set.of(), yRot, xRot, true);
        this.snapTo(location.x(), location.y(), location.z(), yRot, xRot);
    }
}
