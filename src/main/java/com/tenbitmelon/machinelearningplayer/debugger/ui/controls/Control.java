package com.tenbitmelon.machinelearningplayer.debugger.ui.controls;

import com.mojang.brigadier.exceptions.CommandSyntaxException;
import com.tenbitmelon.machinelearningplayer.util.InteractionBuilder;
import com.tenbitmelon.machinelearningplayer.util.Utils;
import io.papermc.paper.adventure.PaperAdventure;
import io.papermc.paper.adventure.providers.ClickCallbackProviderImpl;
import net.kyori.adventure.text.Component;
import net.kyori.adventure.text.TextComponent;
import net.kyori.adventure.text.event.ClickEvent;
import net.kyori.adventure.text.format.ShadowColor;
import net.kyori.adventure.text.format.TextDecoration;
import org.apache.commons.lang3.tuple.MutableTriple;
import org.bukkit.Location;
import org.bukkit.entity.Entity;
import org.bukkit.entity.Interaction;
import org.bukkit.entity.Player;
import org.bukkit.event.player.PlayerInteractEntityEvent;
import org.jetbrains.annotations.NotNull;
import org.joml.Vector3d;

import java.util.*;

import static com.tenbitmelon.machinelearningplayer.MachineLearningPlayer.WORLD;

public abstract class Control {
    public static final float DISPLAY_PIXEL_WIDTH = (1f / 40f);
    public static final ShadowColor HOVERED_SHADOW = ShadowColor.shadowColor(0, 0, 0, 255);
    private final HashMap<UUID, ClickEvent<ClickEvent.Payload.Custom>> interactionEntityToClickEvent = new HashMap<>();
    private final HashMap<UUID, Interaction> uuidToInteraction = new HashMap<>();
    public Component label;
    protected boolean hovered = false;

    public Control(Component label) {
        this.label = label;
    }

    public static Component spacer(int gapWidth) {
        if (gapWidth == 0) return Component.empty();
        // Combination of 4 & 5 pixel spacers or a combination of 2 & 3 pixel spacers
        char filler = gapWidth >= 12 ? ' ' : '.';
        int advance = filler == ' ' ? 4 : 2;
        if (gapWidth == 1) gapWidth = 2;

        int boldCount = gapWidth % advance;
        int normalCount = gapWidth / advance - boldCount;
        return Component.text()
            .append(Component.text(String.valueOf(filler).repeat(normalCount)).decoration(TextDecoration.BOLD, false))
            .append(Component.text(String.valueOf(filler).repeat(boldCount)).decoration(TextDecoration.BOLD, true))
            .build();
    }

    public @NotNull Component renderLabel() {
        return label.append(Component.text("  "));
    }

    public abstract @NotNull Component renderValue();

    public @NotNull Component renderRow(Component renderedLabel, Component renderedValue, int valueColumn) {
        List<Component> labels = Utils.componentLines(renderedLabel);
        List<Component> values = Utils.componentLines(renderedValue);

        TextComponent.Builder row = Component.text();

        for (int i = 0; i < Math.max(labels.size(), values.size()); i++) {
            if (i > 0) row.appendNewline();

            Component labelLine = i < labels.size() ? labels.get(i) : Component.empty();
            row.append(labelLine);

            if (i < values.size()) {
                row.append(spacer(Math.max(0, valueColumn - Utils.componentWidth(labelLine))));
                row.append(values.get(i));
            }
        }

        return row.build();
    }

    public void placeInteractions(Component renderedRow, int lineWidth, int line, Vector3d position, double direction) {
        List<ClickSpan> clickEvents = new ArrayList<>();
        List<Component> lines = Utils.componentLines(renderedRow);
        for (int i = 0; i < lines.size(); i++) {
            for (var event : Utils.findClickEvents(lines.get(i))) {
                clickEvents.add(new ClickSpan(event, line - i));
            }
        }
        if (!clickEvents.isEmpty()) {
            updateInteractionEntities(clickEvents, lineWidth, position, direction);
        } else {
            clearAllInteractions();
        }
    }

    private void updateInteractionEntities(List<ClickSpan> clickEvents, int lineWidth, Vector3d position, double direction) {
        int neededInteractions = clickEvents.size();
        int currentInteractions = interactionEntityToClickEvent.size();
        ArrayList<UUID> uuids = new ArrayList<>(interactionEntityToClickEvent.keySet());

        // Reuse existing interactions and update their click events and positions
        for (int i = 0; i < Math.min(neededInteractions, currentInteractions); i++) {
            MutableTriple<Integer, Integer, ClickEvent<ClickEvent.Payload.Custom>> clickEvent = clickEvents.get(i).bounds();
            Interaction interaction = uuidToInteraction.get(uuids.get(i));
            interactionEntityToClickEvent.put(interaction.getUniqueId(), clickEvent.getRight());

            float interactionWidth = (clickEvent.getMiddle() - clickEvent.getLeft()) * DISPLAY_PIXEL_WIDTH;


            interaction.setInteractionWidth(interactionWidth);
            updateInteractionPosition(interaction, clickEvent, lineWidth, position, direction, clickEvents.get(i).line(), interactionWidth);
        }

        // Create new interactions if we need more
        if (neededInteractions > currentInteractions) {
            for (int i = currentInteractions; i < neededInteractions; i++) {
                MutableTriple<Integer, Integer, ClickEvent<ClickEvent.Payload.Custom>> clickEvent = clickEvents.get(i).bounds();
                float interactionWidth = (clickEvent.getMiddle() - clickEvent.getLeft()) * DISPLAY_PIXEL_WIDTH;

                Interaction interaction = new InteractionBuilder(WORLD)
                    .width(interactionWidth)
                    .height(9 * DISPLAY_PIXEL_WIDTH)
                    .build();
                interaction.setResponsive(true);

                updateInteractionPosition(interaction, clickEvent, lineWidth, position, direction, clickEvents.get(i).line(), interactionWidth);

                UUID interactionId = interaction.getUniqueId();
                uuidToInteraction.put(interactionId, interaction);
                interactionEntityToClickEvent.put(interactionId, clickEvent.getRight());
            }
        }
        // Remove excess interactions if we have too many
        else if (neededInteractions < currentInteractions) {
            for (int i = currentInteractions - 1; i >= neededInteractions; i--) {
                interactionEntityToClickEvent.remove(uuids.get(i));
                Interaction interaction = uuidToInteraction.remove(uuids.get(i));
                if (interaction != null) {
                    interaction.remove();
                }
            }
        }
    }

    private void updateInteractionPosition(Interaction interaction, MutableTriple<Integer, Integer, ClickEvent<ClickEvent.Payload.Custom>> clickEvent, int lineWidth, Vector3d position, double direction, int line, float interactionWidth) {
        Vector3d planarPosition = new Vector3d(
            (1 - lineWidth / 2.0 + clickEvent.getLeft()) * DISPLAY_PIXEL_WIDTH + interactionWidth / 2f,
            (line - 1) * 10 * DISPLAY_PIXEL_WIDTH,
            -interactionWidth / 2f
        );

        double angle = Math.toRadians(-direction + 180);
        planarPosition.rotateAxis(angle, 0, 1, 0);
        planarPosition.add(position);

        interaction.teleport(new Location(WORLD, planarPosition.x, planarPosition.y, planarPosition.z));
    }

    private void clearAllInteractions() {
        for (Interaction interaction : uuidToInteraction.values()) {
            interaction.remove();
        }
        uuidToInteraction.clear();
        interactionEntityToClickEvent.clear();
    }

    public boolean onInteract(PlayerInteractEntityEvent event) {
        if (event.getRightClicked() instanceof Interaction interaction) {
            UUID interactionId = interaction.getUniqueId();
            if (interactionEntityToClickEvent.containsKey(interactionId)) {
                ClickEvent<ClickEvent.Payload.Custom> clickEvent = interactionEntityToClickEvent.get(interactionId);
                if (clickEvent != null) {
                    ClickEvent.Payload.Custom payload = (ClickEvent.Payload.Custom) clickEvent.payload();
                    try {
                        ClickCallbackProviderImpl.ADVENTURE_CLICK_MANAGER.tryRunCallback(
                            event.getPlayer(), PaperAdventure.asVanilla(payload.key()),
                            payload.nbt() == null ? Optional.empty()
                                : Optional.of(payload.nbt().get(PaperAdventure.NBT_CODEC))
                        );
                    } catch (CommandSyntaxException e) {
                        throw new IllegalArgumentException("Invalid Paper click callback NBT", e);
                    }
                    return true;
                }
            }
        }
        return false;
    }

    public boolean onLookAt(Entity targetEntity, Player player) {
        hovered = false;
        if (targetEntity instanceof Interaction interaction) {
            UUID interactionId = interaction.getUniqueId();
            if (interactionEntityToClickEvent.containsKey(interactionId)) {
                hovered = true;
                return true;
            }
        }
        return false;
    }

    public void remove() {
        clearAllInteractions();
    }

    private record ClickSpan(MutableTriple<Integer, Integer, ClickEvent<ClickEvent.Payload.Custom>> bounds, int line) {}
}
