package com.tenbitmelon.machinelearningplayer.debugger.ui;

import com.tenbitmelon.machinelearningplayer.debugger.Debugger;
import com.tenbitmelon.machinelearningplayer.debugger.ui.controls.Control;
import com.tenbitmelon.machinelearningplayer.util.InteractionBuilder;
import com.tenbitmelon.machinelearningplayer.util.TextDisplayBuilder;
import org.bukkit.Color;
import org.bukkit.craftbukkit.entity.CraftInteraction;
import org.bukkit.craftbukkit.entity.CraftTextDisplay;
import org.bukkit.entity.*;
import org.bukkit.event.player.PlayerInteractEntityEvent;
import org.bukkit.util.Vector;
import org.joml.Matrix4f;
import org.joml.Vector3d;

import java.util.UUID;

import static com.tenbitmelon.machinelearningplayer.MachineLearningPlayer.WORLD;

public abstract class UIElement {

    final TextDisplay anchorText;
    final Interaction anchorInteraction;
    public boolean dirty = true;
    Entity anchorEntity;
    Vector3d position = new Vector3d(0, 0, 0);
    double direction = 180;
    private boolean visible = true;
    private boolean destroyed = false;

    public UIElement() {
        anchorText = Debugger.isEnabled() ? new TextDisplayBuilder(WORLD).text("≡≡≡").billboard(Display.Billboard.VERTICAL).teleportDuration(1).build() : null; // Braille Pattern "⠿" (U+283F) or Full Square "⬛" (U+2B1B) or Identical to "≡" (U+2261)
        anchorInteraction = Debugger.isEnabled() ? new InteractionBuilder(WORLD).width(0.5).height(0.3).responsive(true).build() : null;
        Debugger.addElement(this);
    }

    public UIElement(Entity anchor) {
        this();
        this.anchorEntity = anchor;
    }

    public void setPosition(Vector3d position) {
        setPosition(position, direction);
    }

    public void setPosition(Vector3d position, double direction) {
        if (blockUpdate()) return;
        this.direction = direction;
        this.position = position;
        net.minecraft.world.entity.Display.TextDisplay anchorTextHandle = ((CraftTextDisplay) anchorText).getHandle();
        net.minecraft.world.entity.Interaction anchorInteractionHandle = ((CraftInteraction) anchorInteraction).getHandle();
        anchorTextHandle.snapTo(position.x, position.y - 0.3, position.z);
        anchorInteractionHandle.snapTo(position.x, position.y - 0.25, position.z);
    }

    public boolean blockUpdate() {
        return destroyed || !Debugger.isEnabled();
    }

    public void destroy() {
        destroyed = true;
        anchorEntity = null;
        if (anchorText != null) anchorText.remove();
        if (anchorInteraction != null) anchorInteraction.remove();
    }

    public boolean onInteract(PlayerInteractEntityEvent event) {
        if (blockUpdate()) return false;
        Player player = event.getPlayer();
        UUID uniqueId = player.getUniqueId();

        if (Debugger.AWAITING_ANCHOR.containsKey(uniqueId) && Debugger.AWAITING_ANCHOR.get(uniqueId).equals(this)) {
            if (!player.isSneaking()) {
                if (event.getRightClicked() instanceof Display || event.getRightClicked() instanceof Interaction) {
                    return false; // Prevents anchoring to another TextDisplay
                }
                this.anchorEntity = event.getRightClicked();
            }

            //     Attach this display to the anchor
            Debugger.AWAITING_ANCHOR.remove(uniqueId);

            this.anchorText.setBackgroundColor(null);
            this.update();
            return true;
        }


        if (!event.getRightClicked().equals(anchorInteraction)) return false;

        if (player.isSneaking()) {
            //     Prepare to anchor the display
            if (this.anchorEntity != null) {
                this.anchorEntity = null;
            } else {
                Debugger.AWAITING_ANCHOR.put(uniqueId, this);
                this.anchorText.setBackgroundColor(Color.AQUA);
            }
            this.update();
            return true;
        }

        // Just move the display
        if (Debugger.DRAGGED_ELEMENTS.containsKey(uniqueId)) {
            Debugger.DRAGGED_ELEMENTS.remove(uniqueId);
            this.anchorText.setBackgroundColor(null);
        } else {
            Debugger.DRAGGED_ELEMENTS.put(uniqueId, this);
            this.anchorText.setBackgroundColor(Color.GREEN);
        }
        this.update();
        return true;
    }

    public boolean onLookAt(Entity targetEntity, Player player) {
        if (blockUpdate()) return false;
        this.anchorText.text(this.anchorText.text().shadowColor(null));

        if (!anchorInteraction.equals(targetEntity)) return false;

        UUID uniqueId = player.getUniqueId();
        if (Debugger.DRAGGED_ELEMENTS.containsKey(uniqueId)) return false;

        this.anchorText.text(this.anchorText.text().shadowColor(Control.HOVERED_SHADOW));

        return true;
    }

    public void update() {
        if (blockUpdate()) return;
        if (anchorEntity == null) return;

        Vector center = anchorEntity.getBoundingBox().getCenter();
        center.setY(anchorEntity.getBoundingBox().getMaxY() + 1);
        setPosition(center.toVector3d());
    }

    public boolean isVisible() {
        return this.visible;
    }

    public void setVisible(boolean b) {
        if (blockUpdate()) return;
        this.visible = b;
        if (!b) {
            anchorText.setTransformationMatrix(new Matrix4f().scale(0));
            anchorInteraction.setResponsive(false);
        } else {
            anchorText.setTransformationMatrix(new Matrix4f());
            anchorInteraction.setResponsive(true);
        }
    }

    public void setAnchor(Entity entity) {
        this.anchorEntity = entity;
    }
}
