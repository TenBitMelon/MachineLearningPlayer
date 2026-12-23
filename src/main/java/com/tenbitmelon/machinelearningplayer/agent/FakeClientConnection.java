package com.tenbitmelon.machinelearningplayer.agent;

import io.netty.channel.ChannelFutureListener;
import io.netty.channel.embedded.EmbeddedChannel;
import net.minecraft.network.Connection;
import net.minecraft.network.PacketListener;
import net.minecraft.network.ProtocolInfo;
import net.minecraft.network.protocol.Packet;
import net.minecraft.network.protocol.PacketFlow;
import net.minecraft.network.protocol.game.ClientboundSetEntityMotionPacket;
import net.minecraft.world.phys.Vec3;
import org.jetbrains.annotations.Nullable;
import org.jspecify.annotations.NonNull;

public class FakeClientConnection extends Connection {

    private final Agent agent;

    public FakeClientConnection(PacketFlow p, Agent agent) {
        super(p);
        // compat with adventure-platform-fabric. This does NOT trigger other vanilla handlers for establishing a channel
        // also makes #isOpen return true, allowing enderpearls to teleport fake players
        // ((ClientConnectionInterface)this).setChannel(new EmbeddedChannel());
        this.channel = new EmbeddedChannel();

        this.agent = agent;
    }

    @Override
    public void send(@NonNull Packet<?> packet, @Nullable ChannelFutureListener channelFutureListener, boolean flush) {
        if (packet instanceof ClientboundSetEntityMotionPacket(int id, Vec3 movement)) {
            if (id == agent.getId()) {
                agent.actionPack.setVelocity(movement.x(), movement.y(), movement.z());
                agent.syncVelocity = true; // force position update next tick
            }
        }
    }

    @Override
    public void setReadOnly() {
    }

    @Override
    public void handleDisconnection() {
    }

    @Override
    public void setListenerForServerboundHandshake(PacketListener packetListener) {
    }

    @Override
    public <T extends PacketListener> void setupInboundProtocol(ProtocolInfo<T> protocolInfo, T packetListener) {
    }
}