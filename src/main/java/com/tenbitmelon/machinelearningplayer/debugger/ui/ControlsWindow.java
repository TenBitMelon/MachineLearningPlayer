package com.tenbitmelon.machinelearningplayer.debugger.ui;

import com.tenbitmelon.machinelearningplayer.debugger.Debugger;
import com.tenbitmelon.machinelearningplayer.debugger.ui.controls.Control;
import com.tenbitmelon.machinelearningplayer.debugger.ui.controls.TextControl;
import com.tenbitmelon.machinelearningplayer.util.TextDisplayBuilder;
import com.tenbitmelon.machinelearningplayer.util.Utils;
import net.kyori.adventure.text.Component;
import net.kyori.adventure.text.TextComponent;
import org.bukkit.craftbukkit.entity.CraftTextDisplay;
import org.bukkit.entity.Display;
import org.bukkit.entity.Entity;
import org.bukkit.entity.Player;
import org.bukkit.entity.TextDisplay;
import org.bukkit.event.player.PlayerInteractEntityEvent;
import org.bukkit.util.Transformation;
import org.joml.AxisAngle4f;
import org.joml.Matrix4f;
import org.joml.Vector3d;
import org.joml.Vector3f;

import java.util.ArrayList;

import static com.tenbitmelon.machinelearningplayer.MachineLearningPlayer.WORLD;

public class ControlsWindow extends UIElement {

    final TextDisplay display = Debugger.isEnabled() ? new TextDisplayBuilder(WORLD)
        .billboard(Display.Billboard.FIXED)
        .alignment(TextDisplay.TextAlignment.LEFT)
        .lineWidth(2000)
        .teleportDuration(1)
        .build() : null;
    final TextDisplay displayBack = Debugger.isEnabled() ? new TextDisplayBuilder(WORLD)
        .billboard(Display.Billboard.FIXED)
        .alignment(TextDisplay.TextAlignment.LEFT)
        .lineWidth(2000)
        .teleportDuration(1)
        .textOpacity((byte) 4)
        .transformation(new Transformation(new Vector3f(1), new AxisAngle4f(0, 0, 0, 0), new Vector3f(1), new AxisAngle4f(0, 0, 0, 0)))
        .transformationMatrix(new Matrix4f().scale(-1, 1, 1))
        .build() : null;
    private final ArrayList<Control> controls = new ArrayList<>();

    public ControlsWindow() {
        super();
    }

    public void addControl(Control control) {
        if (blockUpdate()) return;
        controls.add(control);
        dirty = true;
    }

    public void addText(String text) {
        if (blockUpdate()) return;
        controls.add(new TextControl(Component.text(text)));
        dirty = true;
    }

    public void addText(String text, String value) {
        if (blockUpdate()) return;
        controls.add(new TextControl(Component.text(text), Component.text(value)));
        dirty = true;
    }

    public void removeControl(Control control) {
        control.remove();
        controls.remove(control);
        dirty = true;
    }

    public void refresh() {
        if (blockUpdate()) return;
        ArrayList<Component> labels = new ArrayList<>();
        ArrayList<Component> values = new ArrayList<>();
        int valueColumn = 0;
        for (Control control : controls) {
            Component label = control.renderLabel();
            labels.add(label);
            values.add(control.renderValue());
            valueColumn = Math.max(valueColumn, Utils.componentWidth(label));
        }
        valueColumn += 4;

        ArrayList<Component> rows = new ArrayList<>();
        int lineWidth = 0;
        int totalLines = 0;
        for (int i = 0; i < controls.size(); i++) {
            Component row = controls.get(i).renderRow(labels.get(i), values.get(i), valueColumn);
            rows.add(row);
            lineWidth = Math.max(lineWidth, Utils.componentWidth(row));
            totalLines += Utils.componentLines(row).size();
        }

        TextComponent.Builder builder = Component.text();
        for (int i = 0; i < controls.size(); i++) {
            Component row = rows.get(i);
            controls.get(i).placeInteractions(row, lineWidth, totalLines, position, direction);
            totalLines -= Utils.componentLines(row).size();
            if (i > 0) builder.appendNewline();
            builder.append(row);
        }

        display.text(builder.build());
        displayBack.text(builder.build());
    }

    public void update() {
        super.update();
        if (blockUpdate()) return;

        if (!dirty) return;
        dirty = false;

        refresh();
    }

    @Override
    public void destroy() {
        super.destroy();
        controls.forEach(Control::remove);
        controls.clear();
        if (display != null) display.remove();
        if (displayBack != null) displayBack.remove();
    }

    @Override
    public boolean onInteract(PlayerInteractEntityEvent event) {
        if (blockUpdate()) return false;
        if (super.onInteract(event)) return true;

        boolean handled = false;
        for (Control control : controls) {
            handled |= control.onInteract(event);
        }
        if (handled) dirty = true;

        return handled;
    }

    @Override
    public boolean onLookAt(Entity targetEntity, Player player) {
        if (blockUpdate()) return false;
        if (super.onLookAt(targetEntity, player)) return true;

        boolean handled = false;
        for (Control control : controls) {
            handled |= control.onLookAt(targetEntity, player);
        }
        if (handled) dirty = true;

        return handled;
    }

    @Override
    public void setPosition(Vector3d position, double direction) {
        if (blockUpdate()) return;
        super.setPosition(position, direction);

        display.setRotation((float) direction - 180, 0);
        displayBack.setRotation((float) direction - 180, 0);
        net.minecraft.world.entity.Display.TextDisplay displayHandle = ((CraftTextDisplay) display).getHandle();
        net.minecraft.world.entity.Display.TextDisplay displayBackHandle = ((CraftTextDisplay) displayBack).getHandle();
        displayHandle.snapTo(position.x, position.y, position.z);
        displayBackHandle.snapTo(position.x, position.y, position.z);

        dirty = true;
    }

}
