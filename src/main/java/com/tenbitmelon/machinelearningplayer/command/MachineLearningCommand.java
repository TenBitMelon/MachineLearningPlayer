package com.tenbitmelon.machinelearningplayer.command;

import com.mojang.brigadier.Command;
import com.mojang.brigadier.arguments.IntegerArgumentType;
import com.mojang.brigadier.builder.LiteralArgumentBuilder;
import com.mojang.brigadier.exceptions.CommandSyntaxException;
import com.mojang.brigadier.tree.CommandNode;
import com.mojang.brigadier.tree.LiteralCommandNode;
import com.tenbitmelon.machinelearningplayer.ExperimentConfig;
import com.tenbitmelon.machinelearningplayer.MachineLearningPlayer;
import com.tenbitmelon.machinelearningplayer.agent.Agent;
import com.tenbitmelon.machinelearningplayer.debugger.Debugger;
import com.tenbitmelon.machinelearningplayer.models.EvaluationManager;
import com.tenbitmelon.machinelearningplayer.models.TrainingManager;
import io.papermc.paper.adventure.providers.ClickCallbackProviderImpl;
import io.papermc.paper.command.brigadier.CommandSourceStack;
import io.papermc.paper.command.brigadier.Commands;
import io.papermc.paper.command.brigadier.PaperCommandSourceStack;
import io.papermc.paper.command.brigadier.argument.ArgumentTypes;
import io.papermc.paper.command.brigadier.argument.resolvers.selector.EntitySelectorArgumentResolver;
import net.kyori.adventure.text.Component;
import net.kyori.adventure.text.format.NamedTextColor;
import net.minecraft.server.MinecraftServer;
import net.minecraft.world.entity.LivingEntity;
import org.bukkit.*;
import org.bukkit.command.CommandSender;
import org.bukkit.craftbukkit.entity.CraftEntity;
import org.bukkit.entity.Entity;
import org.bukkit.entity.Player;
import org.slf4j.event.Level;

import java.lang.reflect.Field;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Consumer;

import static com.tenbitmelon.machinelearningplayer.MachineLearningPlayer.CURRENT_MODE;
import static com.tenbitmelon.machinelearningplayer.MachineLearningPlayer.LOGGER;

@SuppressWarnings("UnstableApiUsage")
public class MachineLearningCommand {

    public static LiteralCommandNode<CommandSourceStack> register(MachineLearningPlayer plugin) {
        LiteralArgumentBuilder<CommandSourceStack> commandBuilder = Commands.literal("ml")
            .executes(ctx -> {
                CommandSender sender = ctx.getSource().getSender();
                sender.sendMessage(("---"));
                sender.sendMessage("Mode: " + CURRENT_MODE);
                Bukkit.getOnlinePlayers().forEach(Player::updateCommands);
                return Command.SINGLE_SUCCESS;
            })
            .then(Commands.literal("mode")
                .executes(ctx -> {
                    if (CURRENT_MODE == null)
                        throw CommandSyntaxException.BUILT_IN_EXCEPTIONS.dispatcherUnknownCommand().create();
                    ctx.getSource().getSender().sendPlainMessage("Mode is already set to " + CURRENT_MODE + ". Restart the server to change modes.");
                    return Command.SINGLE_SUCCESS;
                })
                .then(Commands.literal("eval")
                    .requires(source -> CURRENT_MODE == null)
                    .executes(ctx -> {
                        EvaluationManager.setup();
                        CURRENT_MODE = MachineLearningPlayer.Mode.EVALUATION;
                        Bukkit.getOnlinePlayers().forEach(Player::updateCommands);
                        return Command.SINGLE_SUCCESS;
                    }))
                .then(Commands.literal("train")
                    .requires(source -> CURRENT_MODE == null)
                    .executes(ctx -> {
                        TrainingManager.setup();
                        CURRENT_MODE = MachineLearningPlayer.Mode.TRAINING;
                        Bukkit.getOnlinePlayers().forEach(Player::updateCommands);
                        return Command.SINGLE_SUCCESS;
                    })))
            .then(Commands.literal("debugger")
                .then(Commands.literal("disable"))
                .requires(source -> Debugger.isEnabled())
                .executes(ctx -> {
                    Debugger.disable();
                    Bukkit.getOnlinePlayers().forEach(Player::updateCommands);
                    return Command.SINGLE_SUCCESS;
                })
            )
            .then(logLevels());

        merge(
            commandBuilder,
            TrainingCommands::register,
            EvaluationCommands::register
        );

        return commandBuilder.build();
    }

    public static LiteralArgumentBuilder<CommandSourceStack> logLevels() {
        return Commands.literal("loglevel")
            .then(Commands.literal("debug")
                .executes(ctx -> {
                    boolean wasEnabled = LOGGER.isEnabled(Level.DEBUG);
                    LOGGER.setEnabled(Level.DEBUG, !wasEnabled);
                    ctx.getSource().getSender().sendPlainMessage("Debug logging " + (wasEnabled ? "disabled" : "enabled"));
                    return Command.SINGLE_SUCCESS;
                }))
            .then(Commands.literal("info")
                .executes(ctx -> {
                    LOGGER.setEnabled(Level.INFO, true);
                    ctx.getSource().getSender().sendPlainMessage("Info logging enabled");
                    return Command.SINGLE_SUCCESS;
                }))
            .then(Commands.literal("warn")
                .executes(ctx -> {
                    LOGGER.setEnabled(Level.WARN, true);
                    ctx.getSource().getSender().sendPlainMessage("Warn logging enabled");
                    return Command.SINGLE_SUCCESS;
                }))
            .then(Commands.literal("error")
                .executes(ctx -> {
                    LOGGER.setEnabled(Level.ERROR, true);
                    ctx.getSource().getSender().sendPlainMessage("Error logging enabled");
                    return Command.SINGLE_SUCCESS;
                }))
            .then(Commands.literal("trace")
                .executes(ctx -> {
                    LOGGER.setEnabled(Level.TRACE, true);
                    ctx.getSource().getSender().sendPlainMessage("Trace logging enabled");
                    return Command.SINGLE_SUCCESS;
                }));
    }

    @SafeVarargs
    public static void merge(
        LiteralArgumentBuilder<CommandSourceStack> parent,
        Consumer<LiteralArgumentBuilder<CommandSourceStack>>... registrars
    ) {
        Map<String, List<CommandNode<CommandSourceStack>>> groups =
            new LinkedHashMap<>();

        for (var registrar : registrars) {
            var temporary = Commands.literal("temporary");
            registrar.accept(temporary);

            for (var child : temporary.getArguments()) {
                groups.computeIfAbsent(
                    child.getName(),
                    name -> new ArrayList<>()
                ).add(child);
            }
        }

        for (var entry : groups.entrySet()) {
            var nodes = entry.getValue();

            if (nodes.size() == 1) {
                parent.then(nodes.getFirst());
            } else {
                parent.then(mergeNodes(entry.getKey(), nodes));
            }
        }
    }

    private static LiteralArgumentBuilder<CommandSourceStack> mergeNodes(
        String name,
        List<CommandNode<CommandSourceStack>> nodes
    ) {
        for (var node : nodes) {
            if (!node.getChildren().isEmpty()
                || node.getRedirect() != null
                || node.getCommand() == null) {
                throw new IllegalArgumentException(
                    "Cannot merge complex command: " + name
                );
            }
        }

        return Commands.literal(name)
            .requires(source -> nodes.stream()
                .anyMatch(node -> node.canUse(source)))
            .executes(ctx -> {
                for (var node : nodes) {
                    if (node.canUse(ctx.getSource())) {
                        return node.getCommand().run(ctx);
                    }
                }

                throw CommandSyntaxException.BUILT_IN_EXCEPTIONS
                    .dispatcherUnknownCommand().create();
            });
    }

}
