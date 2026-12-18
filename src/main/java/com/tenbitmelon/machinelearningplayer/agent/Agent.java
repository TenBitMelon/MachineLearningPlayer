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

public class Agent extends ServerPlayer {

    public static int agentCount = 0;
    public final EntityPlayerActionPack actionPack = new EntityPlayerActionPack(this);
    final ControlsWindow debugWindow = Debugger.isEnabled() ? new ControlsWindow() : null;
    final TextControl infoDisplayControl = new TextControl("Latest Info: ");
    private final HashMap<String, TextControl> observationSectionControls = new HashMap<>();
    private boolean ready = false;
    private float damageBlockedThisTick;

    public Agent(MinecraftServer server, ServerLevel level, GameProfile gameProfile, ClientInformation clientInformation) {
        super(server, level, gameProfile, clientInformation);

        if (debugWindow != null) {
            debugWindow.addText("Agent: " + this.getName().getString());
            debugWindow.addControl(new VariableControl(Component.text("Ready"), () -> ready));
            debugWindow.addControl(new VariableControl(Component.text("Sneaking"), () -> actionPack.sneaking ? "Yes" : "No"));
            debugWindow.addControl(new VariableControl(Component.text("Sprinting"), () -> actionPack.sprinting ? "Yes" : "No"));
            debugWindow.addControl(new VariableControl(Component.text("Forward"), () -> actionPack.forward));
            debugWindow.addControl(new VariableControl(Component.text("Strafing"), () -> actionPack.strafing));
            debugWindow.addControl(new VariableControl(Component.text("Jumping"), () -> actionPack.hasAction(EntityPlayerActionPack.ActionType.JUMP) ? "Yes" : "No"));
            debugWindow.addControl(new VariableControl(Component.text("P Jump"), () -> this.jumping ? "Yes" : "No"));
            debugWindow.addControl(new TextControl(""));
            debugWindow.addControl(new TextControl("Info Display:"));
            debugWindow.addControl(infoDisplayControl);
        }

        this.persist = false;
    }

    public static CompletableFuture<Agent> spawn(MinecraftServer server, Location location) {
        CompletableFuture<Agent> agentFuture = new CompletableFuture<>();

        String username = UUID.randomUUID().toString().substring(0, 3) + agentCount++;
        // String username = String.valueOf(agentCount++);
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

    private static String formatObservationArray(float[] values) {
        StringBuilder builder = new StringBuilder("[");
        for (int i = 0; i < values.length; i++) {
            if (i > 0) builder.append(", ");
            builder.append(String.format("%.2f", values[i]));
        }
        return builder.append("]").toString();
    }

    private void addDisplayLine(String name, String value) {
        observationSectionControls.computeIfAbsent(name, key -> {
            TextControl textControl = new TextControl(key, value);
            debugWindow.addControl(textControl);
            return textControl;
        }).setValue(value);
    }

    public void displayObservation(Observation observation) {
        if (debugWindow == null || !Debugger.isEnabled()) return;

        addDisplayLine("Pitch", formatObservationArray(observation.pitch()));
        addDisplayLine("Sprinting", formatObservationArray(observation.sprinting()));
        addDisplayLine("Sneaking", formatObservationArray(observation.sneaking()));
        addDisplayLine("On Ground", formatObservationArray(observation.onGround()));
        addDisplayLine("Observed Health", formatObservationArray(observation.health()));
        addDisplayLine("Invulnerability", formatObservationArray(observation.invulnerability()));
        addDisplayLine("Velocity Vec", formatObservationArray(observation.velocityVec()));
        addDisplayLine("Attack Cooldown", formatObservationArray(observation.attackCooldown()));
        addDisplayLine("Use Duration", formatObservationArray(observation.useDuration()));
        addDisplayLine("Opponent Vec", formatObservationArray(observation.opponentDirectionVec()));
        addDisplayLine("Opponent Distance", formatObservationArray(observation.opponentDistance()));
        addDisplayLine("Opponent Velocity Vec", formatObservationArray(observation.opponentVelocityVec()));
        addDisplayLine("Opponent Look Direction Vec", formatObservationArray(observation.opponentLookDirectionVec()));
        addDisplayLine("Opponent Slot", formatObservationArray(observation.opponentSlot()));
        addDisplayLine("Opponent Sprinting", formatObservationArray(observation.opponentSprinting()));
        addDisplayLine("Opponent Sneaking", formatObservationArray(observation.opponentSneaking()));
        addDisplayLine("Opponent On Ground", formatObservationArray(observation.opponentOnGround()));
        addDisplayLine("Opponent Invulnerability", formatObservationArray(observation.opponentInvulnerability()));
        addDisplayLine("Health", this.getHealth() + "/" + this.getMaxHealth());

        // todo make like image
        float[] heightMap = observation.localHeightMap();
        for (int row = 0; row < 7; row++) {
            addDisplayLine("Local Height Map Row " + row,
                formatObservationArray(Arrays.copyOfRange(heightMap, row * 7, (row + 1) * 7)));
        }

        Action previousAction = new Action(observation.previousAction(), 0);
        addDisplayLine("Previous Forward Move", String.valueOf(previousAction.forwardMoveKey()));
        addDisplayLine("Previous Strafe Move", String.valueOf(previousAction.strafeMoveKey()));
        addDisplayLine("Previous Sprint/Sneak", String.valueOf(previousAction.sprintingSneaking()));
        addDisplayLine("Previous Attack/Use", String.valueOf(previousAction.attackUseItem()));
        addDisplayLine("Previous Jump", String.valueOf(previousAction.jumping()));
        addDisplayLine("Previous Slot", String.valueOf(previousAction.slotChange()));
        addDisplayLine("Previous Look Change (Yaw/Pitch)", formatObservationArray(new float[]{previousAction.lookChange().x, previousAction.lookChange().y}));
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

        float yRot = (float) ((Math.random() - 0.5f) * yawDeviation); // Yaw
        float xRot = (float) (Math.random() * 180.0f - 90.0f); // Pitch
        // float xRot = 0.0f;
        // float yRot = 0.0f;
        this.teleportTo(((CraftWorld) WORLD).getHandle(), location.x(), location.y(), location.z(), Set.of(), yRot, xRot, true);
        this.snapTo(location.x(), location.y(), location.z(), yRot, xRot);
    }
}
