package com.tenbitmelon.machinelearningplayer.command;

import com.mojang.brigadier.Command;
import com.mojang.brigadier.arguments.IntegerArgumentType;
import com.mojang.brigadier.arguments.StringArgumentType;
import com.mojang.brigadier.builder.LiteralArgumentBuilder;
import com.mojang.brigadier.context.CommandContext;
import com.mojang.brigadier.suggestion.SuggestionProvider;
import com.mojang.brigadier.suggestion.Suggestions;
import com.mojang.brigadier.suggestion.SuggestionsBuilder;
import com.tenbitmelon.machinelearningplayer.ExperimentConfig;
import com.tenbitmelon.machinelearningplayer.MachineLearningPlayer;
import com.tenbitmelon.machinelearningplayer.agent.Agent;
import com.tenbitmelon.machinelearningplayer.debugger.Debugger;
import com.tenbitmelon.machinelearningplayer.models.EvaluationCatalog;
import com.tenbitmelon.machinelearningplayer.models.EvaluationManager;
import com.tenbitmelon.machinelearningplayer.models.TrainingManager;
import io.papermc.paper.adventure.providers.ClickCallbackProviderImpl;
import io.papermc.paper.command.brigadier.CommandSourceStack;
import io.papermc.paper.command.brigadier.Commands;
import io.papermc.paper.command.brigadier.argument.ArgumentTypes;
import io.papermc.paper.command.brigadier.argument.resolvers.selector.EntitySelectorArgumentResolver;
import net.kyori.adventure.text.Component;
import net.kyori.adventure.text.TextComponent;
import net.kyori.adventure.text.event.ClickEvent;
import net.kyori.adventure.text.event.HoverEvent;
import net.kyori.adventure.text.format.NamedTextColor;
import net.kyori.adventure.text.format.TextDecoration;
import net.minecraft.commands.arguments.EntityArgument;
import net.minecraft.world.entity.LivingEntity;
import org.bukkit.Bukkit;
import org.bukkit.command.CommandSender;
import org.bukkit.craftbukkit.entity.CraftEntity;
import org.bukkit.entity.Entity;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.reflect.Field;
import java.util.*;
import java.util.concurrent.CompletableFuture;

import static com.tenbitmelon.machinelearningplayer.MachineLearningPlayer.CURRENT_MODE;

@SuppressWarnings("UnstableApiUsage")
public final class EvaluationCommands {

    static void register(LiteralArgumentBuilder<CommandSourceStack> commandBuilder) {
        EvaluationCatalog catalog = EvaluationManager.catalog;
        SuggestionProvider<CommandSourceStack> loaded = (ctx, builder) ->
            suggest(builder, EvaluationManager.loadedAliases()).buildFuture();

        commandBuilder
            .then(Commands.literal("runs")
                .requires(commandSourceStack -> CURRENT_MODE == MachineLearningPlayer.Mode.EVALUATION)
                .executes(ctx -> runListing(ctx, 20))
                .then(Commands.argument("amount", IntegerArgumentType.integer(1))
                    .executes(ctx -> runListing(ctx, IntegerArgumentType.getInteger(ctx, "amount")))))

            .then(Commands.literal("loaded")
                .requires(commandSourceStack -> CURRENT_MODE == MachineLearningPlayer.Mode.EVALUATION)
                .executes(ctx -> {
                    ctx.getSource().getSender().sendMessage(EvaluationManager.loadedModels());
                    return Command.SINGLE_SUCCESS;
                }))
            .then(Commands.literal("load")
                .requires(commandSourceStack -> CURRENT_MODE == MachineLearningPlayer.Mode.EVALUATION)
                .then(Commands.argument("alias", StringArgumentType.word())
                    .suggests((ctx, builder) -> {
                        Set<String> used = EvaluationManager.loadedAliases();
                        return fromCatalog(builder, () -> catalog.experiments().stream()
                            .filter(id -> StringArgumentType.escapeIfRequired(id).equals(id))
                            .filter(id -> !used.contains(id)).toList());
                    })
                    .then(Commands.argument("experiment", StringArgumentType.string())
                        .suggests((ctx, builder) -> {
                            return fromCatalog(builder, () -> catalog.experiments().stream()
                                .map(StringArgumentType::escapeIfRequired).toList());
                        })
                        .then(Commands.argument("checkpoint", IntegerArgumentType.integer(0))
                            .suggests((ctx, builder) -> {
                                String id = StringArgumentType.getString(ctx, "experiment");
                                return fromCatalog(builder, () -> catalog.checkpoints(id));
                            })
                            .executes(ctx -> {
                                CommandSender sender = ctx.getSource().getSender();
                                try {
                                    EvaluationManager.load(StringArgumentType.getString(ctx, "alias"),
                                        StringArgumentType.getString(ctx, "experiment"),
                                        IntegerArgumentType.getInteger(ctx, "checkpoint"));
                                    sender.sendMessage(EvaluationManager.loadedModels());
                                    return Command.SINGLE_SUCCESS;
                                } catch (IllegalArgumentException | IllegalStateException e) {
                                    sender.sendMessage(Component.text(e.getMessage()));
                                    return 0;
                                }
                            })))))
            .then(Commands.literal("unload")
                .requires(commandSourceStack -> CURRENT_MODE == MachineLearningPlayer.Mode.EVALUATION)
                .then(Commands.argument("alias", StringArgumentType.word()).suggests(loaded)
                    .executes(ctx -> {
                        String alias = StringArgumentType.getString(ctx, "alias");
                        if (!EvaluationManager.loadedAliases().contains(alias)) {
                            ctx.getSource().getSender().sendMessage(Component.text("Unknown alias: " + alias));
                            return 0;
                        }
                        EvaluationManager.unload(alias);
                        ctx.getSource().getSender().sendMessage(Component.text("Model unloaded."));
                        return Command.SINGLE_SUCCESS;
                    })))
            .then(Commands.literal("match")
                .requires(commandSourceStack -> CURRENT_MODE == MachineLearningPlayer.Mode.EVALUATION)
                .then(Commands.argument("first", StringArgumentType.word()).suggests(loaded)
                    .then(Commands.argument("second", StringArgumentType.word()).suggests(loaded)
                        .then(Commands.argument("episodes", IntegerArgumentType.integer(1))
                            .executes(ctx -> {
                                try {
                                    EvaluationManager.startMatch(ctx.getArgument("first", String.class), ctx.getArgument("second", String.class), ctx.getArgument("episodes", Integer.class));
                                    ctx.getSource().getSender().sendMessage(EvaluationManager.getDetailedEvaluationSummary());
                                    return Command.SINGLE_SUCCESS;
                                } catch (IllegalArgumentException | IllegalStateException e) {
                                    ctx.getSource().getSender().sendMessage(Component.text(e.getMessage()));
                                    return 0;
                                }
                            }))
                    )))
            .then(Commands.literal("solo")
                .requires(commandSourceStack -> CURRENT_MODE == MachineLearningPlayer.Mode.EVALUATION)
                .then(Commands.argument("alias", StringArgumentType.word()).suggests(loaded)
                    .then(Commands.argument("episodes", IntegerArgumentType.integer(1))
                        .executes(ctx -> {
                            try {
                                EvaluationManager.startMatch(ctx.getArgument("alias", String.class), null, ctx.getArgument("episodes", Integer.class));
                                ctx.getSource().getSender().sendMessage(EvaluationManager.getDetailedEvaluationSummary());
                                return Command.SINGLE_SUCCESS;
                            } catch (IllegalArgumentException | IllegalStateException e) {
                                ctx.getSource().getSender().sendMessage(Component.text(e.getMessage()));
                                return 0;
                            }
                        })
                    )
                ))
            .then(Commands.literal("target")
                .requires(commandSourceStack -> CURRENT_MODE == MachineLearningPlayer.Mode.EVALUATION)
                .then(Commands.argument("target", ArgumentTypes.entity())
                    .executes(ctx -> {
                            EntitySelectorArgumentResolver resolver = ctx.getArgument("target", EntitySelectorArgumentResolver.class);
                            Entity target = resolver.resolve(ctx.getSource()).getFirst();
                            if (target == null) {
                                ctx.getSource().getSender().sendMessage(Component.text("Target not found."));
                                return 0;
                            }
                            net.minecraft.world.entity.Entity handle = ((CraftEntity) target).getHandle();
                            if (!(handle instanceof LivingEntity)) {
                                ctx.getSource().getSender().sendMessage(Component.text("Target is not a living entity."));
                                return 0;
                            }

                            try {
                                EvaluationManager.setTarget((LivingEntity) handle);
                                ctx.getSource().getSender().sendMessage(Component.text("Set evaluation target to " + handle.getName()));
                            } catch (IllegalStateException | IllegalArgumentException e) {
                                ctx.getSource().getSender().sendMessage(Component.text(e.getMessage()));
                            }
                            return Command.SINGLE_SUCCESS;
                        }
                    )
                )
            )
            .then(Commands.literal("run")
                .requires(commandSourceStack -> CURRENT_MODE == MachineLearningPlayer.Mode.EVALUATION)
                .executes(ctx -> {
                    EvaluationManager.runEvaluation = !EvaluationManager.runEvaluation;
                    ctx.getSource().getSender().sendMessage(Component.text("Evaluation started."));
                    return Command.SINGLE_SUCCESS;
                }))
            .then(Commands.literal("stop")
                .requires(commandSourceStack -> CURRENT_MODE == MachineLearningPlayer.Mode.EVALUATION)
                .executes(ctx -> {
                    EvaluationManager.stop();
                    ctx.getSource().getSender().sendMessage(Component.text("Evaluation stopped. Completed episodes saved."));
                    return Command.SINGLE_SUCCESS;
                }))
            .then(Commands.literal("productionRun")
                .requires(commandSourceStack -> CURRENT_MODE == MachineLearningPlayer.Mode.EVALUATION)
                .executes(ctx -> {
                    CommandSender sender = ctx.getSource().getSender();

                    EvaluationManager.sprint = true;
                    EvaluationManager.runEvaluation = true;

                    sender.sendPlainMessage("Starting production run...");
                    Debugger.disable();

                    return Command.SINGLE_SUCCESS;
                }));
    }

    static int runListing(CommandContext<CommandSourceStack> ctx, int amount) {
        List<String> ids;
        try {
            ids = EvaluationManager.catalog.newestExperiments(Integer.MAX_VALUE);
        } catch (IOException e) {
            return 0;
        }

        CommandSender sender = ctx.getSource().getSender();

        if (ids.isEmpty()) {
            sender.sendPlainMessage("No saved runs.");
            return Command.SINGLE_SUCCESS;
        }

        TextComponent header = Component.text("Latest runs", NamedTextColor.GOLD)
            .append(Component.text(" (" + ids.size() + ")", NamedTextColor.GRAY));
        sender.sendMessage(header);

        Set<String> used = EvaluationManager.loadedAliases();

        int count = 0;
        for (String id : ids) {
            TextComponent.Builder line = Component.text().append(Component.text(id + "  ", NamedTextColor.YELLOW));

            List<Integer> checkpoints;
            try {
                checkpoints = EvaluationManager.catalog.checkpoints(id);
            } catch (IOException e) {
                // sender.sendMessage(Component.text("Failed to read checkpoints for " + id + ".", NamedTextColor.RED));
                continue;
            }

            if (checkpoints.isEmpty()) continue;

            for (int checkpoint : checkpoints) {
                String base = id + "-" + checkpoint;
                String alias = base;
                for (int i = 2; used.contains(alias); i++) alias = base + "-" + i;

                String command = "/ml load " + alias + " " + id + " " + checkpoint;

                line.append(Component.text(checkpoint, NamedTextColor.AQUA, TextDecoration.UNDERLINED)
                        .hoverEvent(Component.text(command))
                        .clickEvent(ClickEvent.runCommand(command)))
                    .appendSpace();
            }
            sender.sendMessage(line.build());
            count++;
            if (count >= amount) break;
        }

        return Command.SINGLE_SUCCESS;
    }

    private static CompletableFuture<Suggestions> fromCatalog(SuggestionsBuilder builder, CatalogQuery query) {
        return CompletableFuture.supplyAsync(() -> {
            try {
                return suggest(builder, query.read()).build();
            } catch (IOException | UncheckedIOException | IllegalArgumentException e) {
                return builder.build();
            }
        });
    }

    private static SuggestionsBuilder suggest(SuggestionsBuilder builder, Collection<?> values) {
        String prefix = builder.getRemainingLowerCase();
        for (Object value : values) {
            String text = value.toString();
            String normalized = text.toLowerCase(Locale.ROOT);
            if (!normalized.startsWith(prefix) && !(text.startsWith("\"") && normalized.startsWith(prefix, 1)))
                continue;
            if (value instanceof Integer number) builder.suggest(number);
            else builder.suggest(text);
        }
        return builder;
    }

    @FunctionalInterface
    private interface CatalogQuery {
        Collection<?> read() throws IOException;
    }
}
