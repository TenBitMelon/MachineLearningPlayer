package com.tenbitmelon.mlpagent;

import org.objectweb.asm.Opcodes;
import org.objectweb.asm.tree.*;

final class MovementEventPatches implements Opcodes {
    static final String LISTENER = "net/minecraft/server/network/ServerGamePacketListenerImpl";
    private static final String PLAYER = "net/minecraft/server/level/ServerPlayer";

    private MovementEventPatches() {}

    static void apply(ClassNode node) {
        if (!node.name.equals(LISTENER)) return;
        MethodNode method = node.methods.stream().filter(m -> m.name.equals("handlePlayerPositionChange")
                && m.desc.equals("(DDDFFZZ)V"))
            .findFirst().orElseThrow();
        AbstractInsnNode[] threshold = null;

        int matches = 0;
        for (var instruction : method.instructions.toArray()) {
            if (!(instruction instanceof LdcInsnNode constant) || !Double.valueOf(1.0 / 256).equals(constant.cst))
                continue;

            var start = previousCode(instruction);
            var code = new AbstractInsnNode[14];
            code[0] = start;

            for (int i = 1; i < code.length; i++) {
                code[i] = nextCode(code[i - 1]);
            }

            if (!(code[0] instanceof VarInsnNode delta) || delta.getOpcode() != DLOAD
                || code[1] != instruction || code[2].getOpcode() != DCMPL
                || !(code[3] instanceof JumpInsnNode position) || position.getOpcode() != IFGT
                || code[4].getOpcode() != FLOAD
                || !(code[5] instanceof LdcInsnNode angle) || !Float.valueOf(10).equals(angle.cst)
                || code[6].getOpcode() != FCMPL
                || !(code[7] instanceof JumpInsnNode rotation) || rotation.getOpcode() != IFLE
                || !(code[8] instanceof VarInsnNode self) || self.getOpcode() != ALOAD || self.var != 0
                || !(code[9] instanceof FieldInsnNode player) || player.getOpcode() != GETFIELD
                || !player.name.equals("player") || !player.desc.equals("L" + PLAYER + ";")
                || !(code[10] instanceof MethodInsnNode immobile) || immobile.getOpcode() != INVOKEVIRTUAL
                || !immobile.owner.equals(PLAYER) || !immobile.name.equals("isImmobile") || !immobile.desc.equals("()Z")
                || !(code[11] instanceof JumpInsnNode skip) || skip.getOpcode() != IFNE || skip.label != rotation.label
                || nextCode(position.label) != code[8]
                || code[12].getOpcode() != ALOAD
                || code[13].getOpcode() != ALOAD) continue;
            threshold = code;
            matches++;
        }
        if (matches != 1) throw new IllegalStateException("PlayerMoveEvent threshold shape changed: " + matches);

        JumpInsnNode position = (JumpInsnNode) threshold[3];
        FrameNode frame = null;
        for (AbstractInsnNode instruction = position.label; instruction != threshold[8]; instruction = instruction.getNext()) {
            if (instruction instanceof FrameNode found) frame = found;
        }

        if (frame == null || !frame.stack.isEmpty())
            throw new IllegalStateException("Missing movement threshold frame");

        LabelNode eventBody = new LabelNode();
        InsnList body = new InsnList();
        body.add(eventBody);
        body.add(new FrameNode(F_NEW, frame.local.size(), frame.local.toArray(), 0, null));
        method.instructions.insertBefore(threshold[12], body);

        FieldInsnNode player = (FieldInsnNode) threshold[9];
        InsnList bypass = new InsnList();
        bypass.add(new VarInsnNode(ALOAD, 0));
        bypass.add(new FieldInsnNode(GETFIELD, player.owner, player.name, player.desc));
        bypass.add(new MethodInsnNode(INVOKESTATIC, "com/tenbitmelon/mlpagent/runtime/Hooks", "isAgent", "(Ljava/lang/Object;)Z", false));
        // expression: !isAgent || (delta/angle threshold && !isImmobile).
        bypass.add(new JumpInsnNode(IFEQ, eventBody));
        method.instructions.insertBefore(threshold[0], bypass);
    }

    private static AbstractInsnNode nextCode(AbstractInsnNode instruction) {
        do {
            instruction = instruction.getNext();
        } while (instruction != null && instruction.getOpcode() < 0);
        if (instruction == null) throw new IllegalStateException("Truncated movement threshold");
        return instruction;
    }

    private static AbstractInsnNode previousCode(AbstractInsnNode instruction) {
        do {
            instruction = instruction.getPrevious();
        } while (instruction != null && instruction.getOpcode() < 0);
        if (instruction == null) throw new IllegalStateException("Truncated movement threshold");
        return instruction;
    }
}
