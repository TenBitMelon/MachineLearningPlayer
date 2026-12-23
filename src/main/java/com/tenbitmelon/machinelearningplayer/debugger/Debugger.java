package com.tenbitmelon.machinelearningplayer.debugger;

import com.tenbitmelon.machinelearningplayer.debugger.ui.ControlsWindow;
import com.tenbitmelon.machinelearningplayer.debugger.ui.UIElement;
import com.tenbitmelon.machinelearningplayer.debugger.ui.controls.BooleanControl;
import com.tenbitmelon.machinelearningplayer.debugger.ui.controls.ButtonControl;
import com.tenbitmelon.machinelearningplayer.debugger.ui.controls.VariableControl;
import com.tenbitmelon.machinelearningplayer.models.EvaluationManager;
import com.tenbitmelon.machinelearningplayer.models.TrainingManager;
import com.tenbitmelon.machinelearningplayer.util.Utils;
import io.papermc.paper.adventure.providers.ClickCallbackProviderImpl;
import net.kyori.adventure.text.Component;
import org.bukkit.Bukkit;
import org.bukkit.Location;
import org.bukkit.entity.Entity;
import org.bukkit.entity.Player;
import org.bukkit.event.EventHandler;
import org.bukkit.event.Listener;
import org.bukkit.event.player.PlayerInteractEntityEvent;
import org.bukkit.event.player.PlayerMoveEvent;
import org.bukkit.scheduler.BukkitRunnable;
import org.bukkit.util.RayTraceResult;
import org.joml.Vector3d;
import org.slf4j.event.Level;

import java.lang.reflect.Field;
import java.util.*;

import static com.tenbitmelon.machinelearningplayer.MachineLearningPlayer.*;

public class Debugger {

    public static final HashMap<UUID, UIElement> AWAITING_ANCHOR = new HashMap<>();
    public static final HashMap<UUID, UIElement> DRAGGED_ELEMENTS = new HashMap<>();
    static final ArrayList<UIElement> elements = new ArrayList<>();
    public static ControlsWindow mainDebugWindow = null;
    private static boolean enabled = false;

    private Debugger() {
        throw new IllegalStateException("Utility class");
    }

    public static void addElement(UIElement element) {
        if (isEnabled()) elements.add(element);
    }

    public static void start() {
        if (enabled) return;
        enabled = true;
        mainDebugWindow = new ControlsWindow();
        mainDebugWindow.addText("ML Player Debugger", "Author: TenBitMelon");
        mainDebugWindow.addText(" ");
        mainDebugWindow.addControl(new ButtonControl(Component.text("Start New Spark"), () -> Bukkit.dispatchCommand(Bukkit.getConsoleSender(), "spark profiler stop")));
        mainDebugWindow.addText(" ");
        mainDebugWindow.addControl(new VariableControl(Component.text("Enabled"), Debugger::isEnabled));
        mainDebugWindow.addText(" ");
        mainDebugWindow.addControl(new BooleanControl(Component.text("Log Debug"), () -> LOGGER.isEnabled(Level.DEBUG), (value) -> LOGGER.setEnabled(Level.DEBUG, value)));
        mainDebugWindow.addControl(new BooleanControl(Component.text("Log Info"), () -> LOGGER.isEnabled(Level.INFO), (value) -> LOGGER.setEnabled(Level.INFO, value)));
        mainDebugWindow.addControl(new BooleanControl(Component.text("Log Warn"), () -> LOGGER.isEnabled(Level.WARN), (value) -> LOGGER.setEnabled(Level.WARN, value)));
        mainDebugWindow.addControl(new BooleanControl(Component.text("Log Error"), () -> LOGGER.isEnabled(Level.ERROR), (value) -> LOGGER.setEnabled(Level.ERROR, value)));
        mainDebugWindow.addControl(new BooleanControl(Component.text("Log Trace"), () -> LOGGER.isEnabled(Level.TRACE), (value) -> LOGGER.setEnabled(Level.TRACE, value)));

        // ML Manager Setup Controls
        mainDebugWindow.addText(" ");
        final var ref = new Object() {
            Runnable removeButtons = null;
        };
        ButtonControl setupTraining = new ButtonControl(Component.text("Setup Training"), () -> {
            new BukkitRunnable() {
                @Override
                public void run() {
                    CURRENT_MODE = Mode.TRAINING;
                    TrainingManager.setup();
                    ref.removeButtons.run();
                }
            }.runTaskLater(PLUGIN, 1);
        });
        ButtonControl setupEvaluation = new ButtonControl(Component.text("Setup Evaluation"), () -> {
            new BukkitRunnable() {
                @Override
                public void run() {
                    CURRENT_MODE = Mode.EVALUATION;
                    EvaluationManager.setup();
                    ref.removeButtons.run();
                }
            }.runTaskLater(PLUGIN, 1);
        });
        ref.removeButtons = () -> {
            mainDebugWindow.removeControl(setupEvaluation);
            mainDebugWindow.removeControl(setupTraining);
            Bukkit.getOnlinePlayers().forEach(Player::updateCommands);
        };
        mainDebugWindow.addControl(setupTraining);
        mainDebugWindow.addControl(setupEvaluation);

        mainDebugWindow.setPosition(new Vector3d(16, 3, 16));
    }

    public static boolean isEnabled() {
        return enabled;
    }

    public static void disable() {
        enabled = false;
        for (UIElement element : elements) {
            element.destroy();
        }
        elements.clear();
        AWAITING_ANCHOR.clear();
        DRAGGED_ELEMENTS.clear();

        ClickCallbackProviderImpl.AdventureClick callbackManager = ClickCallbackProviderImpl.ADVENTURE_CLICK_MANAGER;
        Class<?> managerClass = callbackManager.getClass().getSuperclass();
        try {
            Field callbacksField = managerClass.getDeclaredField("callbacks");
            Field queueField = managerClass.getDeclaredField("queue");
            callbacksField.setAccessible(true);
            queueField.setAccessible(true);
            Map<?, ?> callbacks = (Map<?, ?>) callbacksField.get(callbackManager);
            Queue<?> queue = (Queue<?>) queueField.get(callbackManager);
            queue.clear();
            callbacks.clear();
        } catch (ReflectiveOperationException | RuntimeException e) {
            PLUGIN.getLogger().log(java.util.logging.Level.WARNING, "Could not clear Paper Adventure callbacks", e);
        }
    }

    public static void update() {
        if (!isEnabled()) return;
        for (UIElement element : elements) {
            element.update();
        }
        Debugger.mainDebugWindow.refresh();
    }

    public static class DebugListener implements Listener {
        public static final DebugListener INSTANCE = new DebugListener();

        private DebugListener() {}

        @EventHandler(ignoreCancelled = true)
        public void onPlayerMove(PlayerMoveEvent event) {
            if (!isEnabled()) return;
            Player player = event.getPlayer();
            if (DRAGGED_ELEMENTS.containsKey(player.getUniqueId())) {
                UIElement uiElement = DRAGGED_ELEMENTS.get(player.getUniqueId());
                Location location = player.getLocation();
                double facing = Utils.roundRotation(location.getYaw(), 8);
                uiElement.setPosition(location.getDirection().toVector3d().mul(2).add(player.getEyeLocation().toVector().toVector3d()), facing);
                return;
            }

            RayTraceResult rayTraceResult = player.rayTraceEntities(4);
            Entity hitEntity = rayTraceResult == null ? null : rayTraceResult.getHitEntity();
            for (UIElement element : elements) {
                if (element.onLookAt(hitEntity, player)) {
                    return;
                }
            }
        }

        @EventHandler(ignoreCancelled = true)
        public void onPlayerInteractEntity(PlayerInteractEntityEvent event) {
            if (!isEnabled()) return;
            for (UIElement element : elements) {
                if (element.onInteract(event)) {
                    return;
                }
            }
        }
    }
}
