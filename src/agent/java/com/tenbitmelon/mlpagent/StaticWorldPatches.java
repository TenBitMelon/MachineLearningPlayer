package com.tenbitmelon.mlpagent;

import org.objectweb.asm.Opcodes;
import org.objectweb.asm.tree.*;

import java.util.Set;

final class StaticWorldPatches implements Opcodes {
    private static final String BASE = "net/minecraft/world/level/block/state/BlockBehaviour$BlockStateBase";
    private static final String STATE = "net/minecraft/world/level/block/state/BlockState";
    private static final String SHAPE = "net/minecraft/world/phys/shapes/VoxelShape";

    private StaticWorldPatches() {}

    static void apply(ClassNode node, Set<String> enabled) {
        registryResources(node, enabled);
        if (enabled.contains("lazy-datafixer") && node.name.equals("net/minecraft/SharedConstants")) {
            if (node.fields.stream().noneMatch(f -> f.name.equals("CHECK_DATA_FIXER_SCHEMA") && f.desc.equals("Z"))) {
                throw new IllegalStateException("Missing vanilla schema-validation flag");
            }

            for (var method : node.methods)
                if (method.name.equals("<clinit>")) {
                    for (var instruction : method.instructions.toArray())
                        if (instruction.getOpcode() == RETURN) {
                            InsnList flag = new InsnList();
                            flag.add(new InsnNode(ICONST_0));
                            flag.add(new FieldInsnNode(PUTSTATIC, node.name, "CHECK_DATA_FIXER_SCHEMA", "Z"));

                            method.instructions.insertBefore(instruction, flag);
                        }
                }
        }

        if (enabled.contains("lighting") && node.name.equals(BASE)) lighting(node);

        if (enabled.contains("support-cache") && node.name.equals(BASE + "$Cache")) support(node);

        if (enabled.contains("lazy-datafixer") && node.name.equals("net/minecraft/util/datafix/DataFixers")) {
            lazyFixers(node);
        }
    }

    private static void registryResources(ClassNode node, Set<String> enabled) {
        boolean resources = node.name.equals("net/minecraft/resources/ResourceManagerRegistryLoadTask");
        boolean tags = node.name.equals("net/minecraft/tags/TagLoader");
        if (!resources && !tags) return;
        MethodNode method = node.methods.stream().filter(m -> resources
            ? m.name.equals("lambda$load$0") && m.desc.equals("(Lnet/minecraft/resources/FileToIdConverter;)Ljava/util/Map;")
            : m.name.equals("loadTagsForRegistry")).findFirst().orElseThrow();
        InsnList guard = new InsnList();
        for (String feature : java.util.List.of("recipes", "advancements")) {
            if (!enabled.contains(feature)) continue;
            LabelNode next = new LabelNode();
            guard.add(new VarInsnNode(ALOAD, resources ? 0 : 1));
            if (resources)
                guard.add(new MethodInsnNode(INVOKEVIRTUAL, node.name, "registryKey", "()Lnet/minecraft/resources/ResourceKey;", false));
            guard.add(new FieldInsnNode(GETSTATIC, "net/minecraft/core/registries/Registries",
                feature.equals("recipes") ? "RECIPE" : "ADVANCEMENT", "Lnet/minecraft/resources/ResourceKey;"));
            guard.add(new JumpInsnNode(IF_ACMPNE, next));
            guard.add(new MethodInsnNode(INVOKESTATIC, "java/util/Map", "of", "()Ljava/util/Map;", true));
            guard.add(new InsnNode(ARETURN));
            guard.add(next);
            guard.add(new FrameNode(F_SAME, 0, null, 0, null));
        }
        method.instructions.insert(guard);
    }

    private static void lazyFixers(ClassNode node) {
        MethodNode clinit = node.methods.stream().filter(m -> m.name.equals("<clinit>")).findFirst().orElseThrow();
        FieldInsnNode boundary = null;
        int writes = 0;
        for (var instruction : clinit.instructions) {
            if (instruction instanceof FieldInsnNode field && field.owner.equals(node.name) && field.getOpcode() == PUTSTATIC) {
                if (field.name.equals("SAME_NAMESPACED")) boundary = field;
                if (field.name.equals("DATA_FIXER") || field.name.equals("FILE_FIXER")) writes++;
            }
        }
        if (boundary == null || writes != 2 || !clinit.tryCatchBlocks.isEmpty()) {
            throw new IllegalStateException("Data/file fixer initializer shape changed");
        }
        // Keep schema factories in <clinit>; defer the original engine construction unchanged.
        MethodNode factory = new MethodNode(ACC_PRIVATE | ACC_STATIC | ACC_SYNTHETIC,
            "mlp$initializeFixers", "()V", null, null);
        for (var instruction = boundary.getNext(); instruction != null; ) {
            var next = instruction.getNext();
            clinit.instructions.remove(instruction);
            factory.instructions.add(instruction);
            instruction = next;
        }
        // Local-variable scopes can straddle the split. The moved code is straight-line.
        if (clinit.localVariables != null) clinit.localVariables.clear();
        clinit.visibleLocalVariableAnnotations = null;
        clinit.invisibleLocalVariableAnnotations = null;
        clinit.instructions.add(new InsnNode(RETURN));
        for (var field : node.fields) {
            if (field.name.equals("DATA_FIXER") || field.name.equals("FILE_FIXER")) field.access &= ~ACC_FINAL;
        }
        node.methods.add(factory);
    }

    private static void lighting(ClassNode node) {
        MethodNode method = node.methods.stream().filter(m -> m.name.equals("initCache") && m.desc.equals("()V")).findFirst().orElseThrow();
        AbstractInsnNode start = null, end = null;

        for (var instruction : method.instructions.toArray()) {
            if (instruction instanceof FieldInsnNode f && f.getOpcode() == PUTFIELD && f.owner.equals(BASE)) {
                if (f.name.equals("legacySolid")) start = f.getNext();
                if (f.name.equals("isConditionallyFullOpaque")) end = f;
            }
        }

        if (start == null || end == null) throw new IllegalStateException("Lighting cache boundaries changed");

        var after = end.getNext();
        for (var instruction = start; instruction != after; ) {
            var next = instruction.getNext();
            method.instructions.remove(instruction);
            instruction = next;
        }

        InsnList replacement = new InsnList();
        replacement.add(new VarInsnNode(ALOAD, 0));
        replacement.add(new MethodInsnNode(INVOKESTATIC, "net/minecraft/world/phys/shapes/Shapes", "empty", "()L" + SHAPE + ";", false));
        replacement.add(new FieldInsnNode(PUTFIELD, BASE, "occlusionShape", "L" + SHAPE + ";"));
        replacement.add(new VarInsnNode(ALOAD, 0));
        replacement.add(new FieldInsnNode(GETSTATIC, BASE, "EMPTY_OCCLUSION_SHAPES", "[L" + SHAPE + ";"));
        replacement.add(new FieldInsnNode(PUTFIELD, BASE, "occlusionShapesByFace", "[L" + SHAPE + ";"));

        setInt(replacement, "solidRender", "Z", false);
        setInt(replacement, "propagatesSkylightDown", "Z", true);
        setInt(replacement, "lightDampening", "I", false);
        setInt(replacement, "isConditionallyFullOpaque", "Z", false);

        method.instructions.insertBefore(after, replacement);
        if (method.localVariables != null) method.localVariables.clear();
        method.visibleLocalVariableAnnotations = null;
        method.invisibleLocalVariableAnnotations = null;
    }

    private static void setInt(InsnList instructions, String name, String descriptor, boolean value) {
        instructions.add(new VarInsnNode(ALOAD, 0));
        instructions.add(new InsnNode(value ? ICONST_1 : ICONST_0));
        instructions.add(new FieldInsnNode(PUTFIELD, BASE, name, descriptor));
    }

    private static void support(ClassNode node) {
        node.fields.add(new FieldNode(ACC_PRIVATE | ACC_FINAL, "mlp$state", "L" + STATE + ";", null, null));

        int changed = 0;
        for (var method : node.methods)
            if (method.name.equals("<init>")) {
                for (var instruction : method.instructions.toArray()) {
                    if (instruction instanceof MethodInsnNode call && call.owner.equals("net/minecraft/world/level/block/SupportType") && call.name.equals("isSupporting")) {
                        InsnList discard = new InsnList();
                        for (int i = 0; i < 5; i++) {
                            discard.add(new InsnNode(POP));
                        }
                        discard.add(new InsnNode(ICONST_0));

                        method.instructions.insertBefore(call, discard);
                        method.instructions.remove(call);
                        changed++;
                    }

                    if (instruction.getOpcode() == RETURN) {
                        InsnList save = new InsnList();
                        save.add(new VarInsnNode(ALOAD, 0));
                        save.add(new VarInsnNode(ALOAD, 1));
                        save.add(new FieldInsnNode(PUTFIELD, node.name, "mlp$state", "L" + STATE + ";"));

                        method.instructions.insertBefore(instruction, save);
                    }
                }
            }

        if (changed != 1) throw new IllegalStateException("Support cache constructor changed");

        MethodNode query = node.methods.stream().filter(m -> m.name.equals("isFaceSturdy")).findFirst().orElseThrow();
        query.instructions.clear();
        if (query.localVariables != null) query.localVariables.clear();

        query.visitVarInsn(ALOAD, 2);
        query.visitVarInsn(ALOAD, 0);
        query.visitFieldInsn(GETFIELD, node.name, "mlp$state", "L" + STATE + ";");
        query.visitFieldInsn(GETSTATIC, "net/minecraft/world/level/EmptyBlockGetter", "INSTANCE", "Lnet/minecraft/world/level/EmptyBlockGetter;");
        query.visitFieldInsn(GETSTATIC, "net/minecraft/core/BlockPos", "ZERO", "Lnet/minecraft/core/BlockPos;");
        query.visitVarInsn(ALOAD, 1);
        query.visitMethodInsn(INVOKEVIRTUAL, "net/minecraft/world/level/block/SupportType", "isSupporting", "(L" + STATE + ";Lnet/minecraft/world/level/BlockGetter;Lnet/minecraft/core/BlockPos;Lnet/minecraft/core/Direction;)Z", false);
        query.visitInsn(IRETURN);
        query.visitMaxs(5, 3);
    }
}
