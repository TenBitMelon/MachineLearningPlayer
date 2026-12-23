package com.tenbitmelon.machinelearningplayer;

import com.tenbitmelon.machinelearningplayer.agent.Agent;
import com.tenbitmelon.machinelearningplayer.command.MachineLearningCommand;
import com.tenbitmelon.machinelearningplayer.debugger.Debugger;
import com.tenbitmelon.machinelearningplayer.debugger.Logger;
import com.tenbitmelon.machinelearningplayer.models.EvaluationManager;
import com.tenbitmelon.machinelearningplayer.models.TrainingManager;
import io.papermc.paper.command.brigadier.Commands;
import io.papermc.paper.event.player.PlayerFailMoveEvent;
import io.papermc.paper.plugin.lifecycle.event.types.LifecycleEvents;
import net.kyori.adventure.text.Component;
import net.minecraft.server.level.ServerPlayer;
import net.minecraft.world.entity.LivingEntity;
import org.bukkit.*;
import org.bukkit.craftbukkit.entity.CraftEntity;
import org.bukkit.craftbukkit.entity.CraftPlayer;
import org.bukkit.entity.Entity;
import org.bukkit.entity.Player;
import org.bukkit.event.EventHandler;
import org.bukkit.event.Listener;
import org.bukkit.event.player.PlayerInteractEntityEvent;
import org.bukkit.event.player.PlayerJoinEvent;
import org.bukkit.event.player.PlayerVelocityEvent;
import org.bukkit.event.world.WorldLoadEvent;
import org.bukkit.inventory.EquipmentSlot;
import org.bukkit.plugin.PluginManager;
import org.bukkit.plugin.java.JavaPlugin;
import org.bukkit.scheduler.BukkitRunnable;
import org.bytedeco.cuda.presets.cudnn;
import org.bytedeco.cuda.presets.cupti;
import org.bytedeco.javacpp.Loader;
import org.bytedeco.javacpp.Pointer;
import org.bytedeco.javacpp.presets.javacpp;
import org.bytedeco.openblas.presets.openblas;
import org.bytedeco.pytorch.presets.torch;
import org.bytedeco.pytorch.presets.torch_cuda;
import org.slf4j.event.Level;

import java.io.IOException;
import java.nio.file.*;

@SuppressWarnings("UnstableApiUsage")
public final class MachineLearningPlayer extends JavaPlugin implements Listener {

    public static World WORLD = null;
    public static Mode CURRENT_MODE = null;
    public static Logger LOGGER = null;
    public static MachineLearningPlayer PLUGIN = null;

    static {
        if (System.getProperty("org.bytedeco.javacpp.pathsFirst") == null) {
            System.setProperty("org.bytedeco.javacpp.pathsFirst", "false");
        }
        if (System.getProperty("org.bytedeco.javacpp.platform.extension") == null) {
            System.setProperty("org.bytedeco.javacpp.platform.extension", "-gpu");
        }
        // System.setProperty("org.bytedeco.javacpp.noPointerGC", "false");
        // System.setProperty("org.bytedeco.javacpp.maxbytes", "5G");
        if (System.getProperty("org.bytedeco.javacpp.maxphysicalbytes") == null) {
            System.setProperty("org.bytedeco.javacpp.maxphysicalbytes", "16G");
        }

        // System.setProperty("org.bytedeco.javacpp.logger.debug", "true");
        // System.setProperty("org.bytedeco.javacpp.logger.level", "debug");
        // Loader.load(org.bytedeco.pytorch.presets.torch_cuda.class);

        // System.setProperty("org.bytedeco.javacpp.logger.debug", "true");
        // System.setProperty("org.bytedeco.javacpp.logger.level", "debug");
        // System.setProperty("org.bytedeco.openblas.load", "mkl");
        //
        Loader.load(javacpp.class);
        Loader.load(openblas.class);
        Loader.load(cupti.class);
        Loader.load(cudnn.class);
        Loader.load(torch.class);
        Loader.load(torch_cuda.class);
    }

    private WatchService watchService;
    private Thread watchThread;

    @Override
    public void onEnable() {
        PLUGIN = this;
        WORLD = Bukkit.getWorlds().getFirst();

        // System.out.println("org.bytedeco.openblas.global.openblas.blas_get_num_threads() = " + openblas.blas_get_num_threads());
        //
        // int info = openblas.LAPACKE_dgetrf(openblas.LAPACK_ROW_MAJOR, 2, 2, new double[]{1.0, 2.0, 3.0, 4.0}, 2, new int[]{0, 0});
        // System.out.println("openblas.LAPACKE_dgetrf() info = " + info);
        //
        // System.out.println("torch.cuda_is_available() = " + org.bytedeco.pytorch.global.torch.cuda_is_available());
        // System.out.println("torch.cuda_device_count() = " + org.bytedeco.pytorch.global.torch.cuda_device_count());
        // System.out.println("torch.hasCUDA() = " + torch.hasCUDA());
        // //
        // Device device = new Device("cuda:0");
        // System.out.println("device = " + device);
        // System.out.println("is_cuda = " + device.is_cuda());
        // System.out.println("is_cpu = " + device.is_cpu());
        // System.out.println("type = " + device.type().toString());

        LOGGER = new Logger();
        LOGGER.setEnabled(Level.DEBUG, false);
        LOGGER.info(
            "JavaCPP config: maxBytes={}, maxPhysicalBytes={}, nativeAllocationTracer={}",
            Pointer.maxBytes(),
            Pointer.maxPhysicalBytes(),
            System.getProperty("org.bytedeco.javacpp.nativeAllocationTracer")
        );

        for (World world : Bukkit.getWorlds()) {
            initializeWorld(world);
        }

        PluginManager pluginManager = getServer().getPluginManager();
        pluginManager.registerEvents(this, this);
        pluginManager.registerEvents(Debugger.DebugListener.INSTANCE, this);

        Debugger.start();

        this.getLifecycleManager().registerEventHandler(LifecycleEvents.COMMANDS, event -> {
            final Commands commands = event.registrar();
            commands.register(MachineLearningCommand.register(this), "Run the machine learning command");
        });

        LOGGER.info("Hello, Machine Learning Player is starting!");

        // Load experiment from file
        // -DexperimentId=%EXPERIMENT%
        String experimentId = System.getProperty("experimentId");
        String evaluationId = System.getProperty("evaluationId");
        boolean productionEvaluation = evaluationId != null && !evaluationId.isEmpty() && !evaluationId.equals("null");
        boolean productionTraining = experimentId != null && !experimentId.isEmpty() && !experimentId.equals("null");

        if (productionEvaluation) {
            Bukkit.getScheduler().runTaskLater(this, () -> {
                try {
                    CURRENT_MODE = Mode.EVALUATION;
                    EvaluationManager.setupAutomatic(evaluationId);
                } catch (Throwable failure) {
                    LOGGER.error("Failed to start evaluation {}: {}", evaluationId, failure);
                    failure.printStackTrace();
                    Bukkit.shutdown();
                    return;
                }

                new BukkitRunnable() {
                    @Override
                    public void run() {
                        Bukkit.dispatchCommand(Bukkit.getConsoleSender(), "ml productionRun");
                    }
                }.runTaskLater(MachineLearningPlayer.PLUGIN, 100);
            }, 10);
        } else if (productionTraining) {
            LOGGER.info("Loading experiment from file: {}", experimentId);
            TrainingManager.args = ExperimentConfig.fromFile("training/" + experimentId + "/args.yaml");

            new BukkitRunnable() {
                @Override
                public void run() {
                    CURRENT_MODE = Mode.TRAINING;
                    TrainingManager.quitOnFinish = true;
                    try {
                        TrainingManager.setup();
                    } catch (Throwable t) {
                        TrainingManager.onFatalSetupError(t);
                        return;
                    }

                    new BukkitRunnable() {
                        @Override
                        public void run() {
                            Bukkit.dispatchCommand(Bukkit.getConsoleSender(), "ml productionRun");
                        }
                    }.runTaskLater(MachineLearningPlayer.PLUGIN, 100);

                }
            }.runTaskLater(this, 10);
        }

        new BukkitRunnable() {
            @Override
            public void run() {
                // TODO: Run the models every-other tick instead of every tick
                Debugger.update();
                EvaluationManager.evaluationStep();
                TrainingManager.trainingStep();
            }
        }.runTaskTimer(this, 0, 1);

        if (!(productionEvaluation || productionTraining)) {
            Path pluginDir = getDataFolder().getParentFile().toPath();
            try {
                watchService = FileSystems.getDefault().newWatchService();
                pluginDir.register(watchService, StandardWatchEventKinds.ENTRY_MODIFY, StandardWatchEventKinds.ENTRY_CREATE);
            } catch (IOException e) {
                throw new RuntimeException(e);
            }
            LOGGER.info("Watching plugin directory for changes: {}", pluginDir);

            watchThread = new Thread(() -> {
                try {
                    while (!Thread.currentThread().isInterrupted()) {
                        WatchKey key = watchService.take();
                        try {
                            for (WatchEvent<?> event : key.pollEvents()) {
                                Path context = (Path) event.context();
                                if (context.toString().endsWith(".jar")) {
                                    Bukkit.restart();
                                    return;
                                }
                            }
                        } finally {
                            key.reset();
                        }
                    }
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                } catch (ClosedWatchServiceException ignored) {
                    // Expected on disable when watchService.close() is called.
                }
            }, "MLP-PluginDirWatcher");
            watchThread.setDaemon(true);
            watchThread.start();
        }
    }

    @Override
    public void onDisable() {
        Debugger.disable();
        TrainingManager.shutdown();
        EvaluationManager.shutdown();

        if (watchService != null) {
            try {
                watchService.close();
            } catch (IOException e) {
                throw new RuntimeException(e);
            }
        }
        if (watchThread != null) {
            try {
                watchThread.join(5000);
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }

        for (World world : Bukkit.getWorlds()) {
            for (Entity entity : world.getEntities()) {
                if (entity instanceof Player player) {
                    if (player.getGameMode() == GameMode.CREATIVE) {
                        player.teleport(new Location(world, 16, 5, 20, 180, 0));
                    } else {
                        player.kick();
                    }
                } else {
                    entity.remove();
                }
            }
        }
    }

    @EventHandler
    public void onPlayerJoin(PlayerJoinEvent event) {
        event.getPlayer().sendMessage(Component.text("Hello, " + event.getPlayer().getName() + "!"));
    }

    @EventHandler
    public void onPlayerFailMove(PlayerFailMoveEvent event) {
        event.setAllowed(true);
    }

    @EventHandler
    public void onPlayerVelocity(PlayerVelocityEvent e) {
        ServerPlayer handle = ((CraftPlayer) e.getPlayer()).getHandle();
        if (handle instanceof Agent) {
            e.setCancelled(true);
        }
    }

    @EventHandler
    public void onPlayerEntityInteract(PlayerInteractEntityEvent event) {
        if (event.getHand() != EquipmentSlot.HAND) return;
        Entity entity = event.getRightClicked();
        Player player = event.getPlayer();
        if (!player.isSneaking()) return;
        if (CURRENT_MODE == MachineLearningPlayer.Mode.EVALUATION) {
            net.minecraft.world.entity.Entity handle = ((CraftEntity) entity).getHandle();
            if (!(handle instanceof LivingEntity)) {
                player.sendPlainMessage("Target must be a living entity.");
                return;
            }
            try {
                EvaluationManager.setTarget((LivingEntity) handle);
                Component name = handle instanceof Agent agent ? agent.displayLabel() : entity.name();
                player.sendMessage(Component.text("Set evaluation target to ").append(name));
            } catch (IllegalStateException | IllegalArgumentException e) {
                player.sendMessage(Component.text(e.getMessage()));
            }
        }
    }

    @EventHandler
    public void onWorldLoad(WorldLoadEvent event) {
        initializeWorld(event.getWorld());
    }

    private void initializeWorld(World world) {
        world.setTime(0);
        world.setWeatherDuration(0);
        world.setStorm(false);
        world.setThundering(false);
        world.setGameRule(GameRules.ADVANCE_TIME, false);
        world.setGameRule(GameRules.ADVANCE_WEATHER, false);
        world.setGameRule(GameRules.SPAWN_MOBS, false);
        world.setGameRule(GameRules.RANDOM_TICK_SPEED, 0);
        world.setGameRule(GameRules.ENTITY_DROPS, false);
        world.setGameRule(GameRules.BLOCK_DROPS, false);
        world.setGameRule(GameRules.MOB_DROPS, false);
        world.setGameRule(GameRules.SPAWN_PHANTOMS, false);
        world.setGameRule(GameRules.IMMEDIATE_RESPAWN, true);
        world.setGameRule(GameRules.KEEP_INVENTORY, true);
        world.setAutoSave(false);

        for (Entity entity : world.getEntities()) {
            if (entity instanceof Player player) {
                if (player.getGameMode() == GameMode.CREATIVE) {
                    player.teleport(new Location(world, 16, 5, 20, 180, 0));
                } else {
                    player.kick();
                }
            } else {
                entity.remove();
            }
        }

        for (Chunk forceLoadedChunk : world.getForceLoadedChunks()) {
            forceLoadedChunk.setForceLoaded(false);
        }
    }

    public enum Mode {
        TRAINING,
        EVALUATION
    }

}
