package com.tenbitmelon.machinelearningplayer.command;

import com.mojang.brigadier.Command;
import com.mojang.brigadier.arguments.IntegerArgumentType;
import com.mojang.brigadier.arguments.StringArgumentType;
import com.mojang.brigadier.builder.LiteralArgumentBuilder;
import com.tenbitmelon.machinelearningplayer.MachineLearningPlayer;
import com.tenbitmelon.machinelearningplayer.debugger.Debugger;
import com.tenbitmelon.machinelearningplayer.models.EvaluationManager;
import com.tenbitmelon.machinelearningplayer.models.TrainingManager;
import io.papermc.paper.adventure.providers.ClickCallbackProviderImpl;
import io.papermc.paper.command.brigadier.CommandSourceStack;
import io.papermc.paper.command.brigadier.Commands;
import org.bukkit.Bukkit;
import org.bukkit.command.CommandSender;

import java.lang.reflect.Field;
import java.util.Map;

import static com.tenbitmelon.machinelearningplayer.MachineLearningPlayer.CURRENT_MODE;

@SuppressWarnings("UnstableApiUsage")
public class TrainingCommands {
    public static void register(LiteralArgumentBuilder<CommandSourceStack> commandBuilder) {
        commandBuilder
            .then(Commands.literal("sprint")
                .requires(commandSourceStack -> CURRENT_MODE == MachineLearningPlayer.Mode.TRAINING)
                .executes(ctx -> {
                    TrainingManager.sprint = !TrainingManager.sprint;
                    ctx.getSource().getSender().sendPlainMessage("Sprinting " + (TrainingManager.sprint ? "enabled" : "disabled"));
                    return Command.SINGLE_SUCCESS;
                }))
            .then(Commands.literal("run")
                .requires(commandSourceStack -> CURRENT_MODE == MachineLearningPlayer.Mode.TRAINING)
                .executes(ctx -> {
                    TrainingManager.runTraining = !TrainingManager.runTraining;
                    ctx.getSource().getSender().sendPlainMessage("Run training " + (TrainingManager.runTraining ? "enabled" : "disabled"));
                    return Command.SINGLE_SUCCESS;
                }))
            .then(Commands.literal("productionRun")
                .requires(commandSourceStack -> CURRENT_MODE == MachineLearningPlayer.Mode.TRAINING)
                .executes(ctx -> {
                    CommandSender sender = ctx.getSource().getSender();

                    TrainingManager.sprint = true;
                    TrainingManager.runTraining = true;

                    sender.sendPlainMessage("Starting production run...");
                    Debugger.disable();

                    return Command.SINGLE_SUCCESS;
                }))
            .then(Commands.literal("config")
                .requires(commandSourceStack -> CURRENT_MODE == MachineLearningPlayer.Mode.TRAINING)
                .executes(ctx -> {
                    CommandSender sender = ctx.getSource().getSender();
                    sender.sendPlainMessage("--- Environment Config");
                    sender.sendPlainMessage(TrainingManager.args.toString().replace(", ", "\n"));
                    return Command.SINGLE_SUCCESS;
                }));
    }
}
