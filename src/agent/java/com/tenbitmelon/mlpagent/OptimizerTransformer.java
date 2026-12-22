package com.tenbitmelon.mlpagent;

import java.lang.instrument.ClassFileTransformer;
import java.security.MessageDigest;
import java.security.ProtectionDomain;
import java.util.*;

import org.objectweb.asm.*;
import org.objectweb.asm.tree.*;

final class OptimizerTransformer implements ClassFileTransformer {
    private static final String MC = "net/minecraft/";
    private static final String BRIDGE = "com/tenbitmelon/mlpagent/runtime/Hooks";
    private static final String PREPARE = "(L" + MC + "server/packs/resources/ResourceManager;L" + MC + "util/profiling/ProfilerFiller;)";
    private static final String TICK = "(L" + MC + "world/level/block/state/BlockState;L" + MC + "server/level/ServerLevel;L" + MC + "core/BlockPos;L" + MC + "util/RandomSource;)V";
    private static final String NEIGHBOR = "(L" + MC + "world/level/block/state/BlockState;L" + MC + "world/level/Level;L" + MC + "core/BlockPos;L" + MC + "world/level/block/Block;L" + MC + "world/level/redstone/Orientation;Z)V";
    private static final List<Rule> RULES = rules();
    static final Set<String> FEATURES = RULES.stream().map(Rule::feature)
        .collect(java.util.stream.Collectors.toUnmodifiableSet());
    private final Map<String, List<Rule>> targets;
    private final Set<String> enabled;
    private final Properties fingerprints = new Properties();
    OptimizerTransformer(Set<String> enabled) throws Exception {
        this.enabled = Set.copyOf(enabled);
        targets = RULES.stream()
            .filter(rule -> enabled.contains(rule.feature))
            .collect(java.util.stream.Collectors.groupingBy(Rule::owner));

        try (var input = getClass().getResourceAsStream("/paper-1.21.5-101.properties")) {
            if (input == null) throw new IllegalStateException("Missing Paper fingerprints");
            fingerprints.load(input);
        }
    }

    private static List<Rule> rules() {
        List<Rule> r = new ArrayList<>();
        r.add(new Rule("recipes", MC + "world/item/crafting/RecipeManager", "prepare", PREPARE + "L" + MC + "world/item/crafting/RecipeMap;", "recipes"));
        r.add(new Rule("advancements", MC + "server/ServerAdvancementManager", "prepare", PREPARE + "Ljava/util/Map;", "advancements"));
        r.add(new Rule("functions", MC + "server/ServerFunctionLibrary", "reload", "(L" + MC + "server/packs/resources/PreparableReloadListener$PreparationBarrier;L" + MC + "server/packs/resources/ResourceManager;Ljava/util/concurrent/Executor;Ljava/util/concurrent/Executor;)Ljava/util/concurrent/CompletableFuture;", "barrier"));
        r.add(new Rule("functions", MC + "server/ServerFunctionManager", "tick", "()V", "void"));
        String level = MC + "server/level/ServerLevel";
        r.add(new Rule("player-move-events", MC + "server/network/ServerGamePacketListenerImpl", "handleMovePlayer", "(L" + MC + "network/protocol/game/ServerboundMovePlayerPacket;)V", "custom"));
        r.add(new Rule("weather", level, "advanceWeatherCycle", "()V", "void"));
        r.add(new Rule("weather", level, "tickPrecipitation", "(L" + MC + "core/BlockPos;)V", "void"));
        r.add(new Rule("weather", MC + "world/level/Level", "isRaining", "()Z", "false"));
        r.add(new Rule("weather", MC + "world/level/Level", "isThundering", "()Z", "false"));
        r.add(new Rule("weather", MC + "world/level/Level", "getRainLevel", "(F)F", "zeroFloat"));
        r.add(new Rule("weather", MC + "world/level/Level", "getThunderLevel", "(F)F", "zeroFloat"));
        r.add(new Rule("spawning", level, "tickCustomSpawners", "(ZZ)V", "void"));
        r.add(new Rule("spawning", MC + "world/level/NaturalSpawner", "spawnForChunk", "(L" + MC + "server/level/ServerLevel;L" + MC + "world/level/chunk/LevelChunk;L" + MC + "world/level/NaturalSpawner$SpawnState;Ljava/util/List;)V", "void"));
        r.add(new Rule("spawning", MC + "world/level/BaseSpawner", "serverTick", "(L" + MC + "server/level/ServerLevel;L" + MC + "core/BlockPos;)V", "void"));
        r.add(new Rule("random-ticks", level, "optimiseRandomTick", "(L" + MC + "world/level/chunk/LevelChunk;I)V", "void"));
        String blocks = MC + "world/level/block/";
        r.add(new Rule("redstone", blocks + "RedStoneWireBlock", "updatePowerStrength", "(L" + MC + "world/level/Level;L" + MC + "core/BlockPos;L" + MC + "world/level/block/state/BlockState;L" + MC + "world/level/redstone/Orientation;Z)V", "void"));
        for (String block : List.of("DiodeBlock", "ObserverBlock", "RedstoneTorchBlock")) {
            r.add(new Rule("redstone", blocks + block, "tick", TICK, "void"));
        }
        for (String block : List.of("RedStoneWireBlock", "DiodeBlock", "RedstoneTorchBlock")) {
            r.add(new Rule("redstone", blocks + block, "neighborChanged", NEIGHBOR, "void"));
        }
        r.add(new Rule("fire", blocks + "FireBlock", "tick", TICK, "void"));
        r.add(new Rule("map-colors", "org/bukkit/craftbukkit/map/CraftMapColorCache", "initCache", "()Ljava/util/concurrent/CompletableFuture;", "future"));
        r.add(new Rule("shape-warmup", MC + "world/level/block/state/BlockBehaviour$BlockStateBase", "initCaches", "(L" + MC + "world/phys/shapes/VoxelShape;Z)V", "void"));
        r.add(new Rule("lazy-diagnostics", MC + "CrashReport", "preload", "()V", "void"));
        r.add(new Rule("lazy-datafixer", MC + "util/datafix/DataFixers", "getDataFixer", "()Lcom/mojang/datafixers/DataFixer;", "lazyFixer"));
        r.add(new Rule("lazy-datafixer", MC + "util/datafix/DataFixers", "optimize", "(Ljava/util/Set;)Ljava/util/concurrent/CompletableFuture;", "future"));
        r.add(new Rule("lazy-datafixer", MC + "SharedConstants", "<clinit>", "()V", "custom"));
        r.add(new Rule("no-legacy-mappings", "io/papermc/paper/util/MappingEnvironment", "hasMappings", "()Z", "false"));
        r.add(new Rule("lighting", MC + "world/level/block/state/BlockBehaviour$BlockStateBase", "initCache", "()V", "custom"));
        r.add(new Rule("support-cache", MC + "world/level/block/state/BlockBehaviour$BlockStateBase$Cache", "isFaceSturdy", "(L" + MC + "core/Direction;L" + MC + "world/level/block/SupportType;)Z", "custom"));
        String star = "ca/spottedleaf/moonrise/patches/starlight/light/";
        r.add(new Rule("lighting", star + "StarLightInterface", "getSkyLightEngine", "()L" + star + "SkyStarLightEngine;", "null"));
        r.add(new Rule("lighting", star + "StarLightInterface", "getBlockLightEngine", "()L" + star + "BlockStarLightEngine;", "null"));
        r.add(new Rule("lighting", star + "StarLightInterface", "releaseSkyLightEngine", "(L" + star + "SkyStarLightEngine;)V", "void"));
        r.add(new Rule("lighting", star + "StarLightInterface", "releaseBlockLightEngine", "(L" + star + "BlockStarLightEngine;)V", "void"));
        r.add(new Rule("lighting", star + "StarLightInterface", "blockChange", "(L" + MC + "core/BlockPos;)L" + star + "StarLightInterface$LightQueue$ChunkTasks;", "null"));
        r.add(new Rule("lighting", star + "StarLightInterface", "sectionChange", "(L" + MC + "core/SectionPos;Z)L" + star + "StarLightInterface$LightQueue$ChunkTasks;", "null"));
        r.add(new Rule("lighting", MC + "network/protocol/game/ClientboundLightUpdatePacketData", "prepareSectionData", "(L" + MC + "world/level/ChunkPos;L" + MC + "world/level/lighting/LevelLightEngine;L" + MC + "world/level/LightLayer;ILjava/util/BitSet;Ljava/util/BitSet;Ljava/util/List;)V", "fullSkylight"));
        r.add(new Rule("lighting", MC + "server/level/ThreadedLevelLightEngine", "checkBlock", "(L" + MC + "core/BlockPos;)V", "void"));
        r.add(new Rule("lighting", MC + "server/level/ThreadedLevelLightEngine", "updateSectionStatus", "(L" + MC + "core/SectionPos;Z)V", "void"));
        r.add(new Rule("fluids", level, "tickFluid", "(L" + MC + "core/BlockPos;L" + MC + "world/level/material/Fluid;)V", "void"));
        r.add(new Rule("block-updates", level, "tickBlock", "(L" + MC + "core/BlockPos;L" + MC + "world/level/block/Block;)V", "void"));
        r.add(new Rule("block-updates", level, "runBlockEvents", "()V", "void"));
        r.add(new Rule("block-updates", level, "blockEvent", "(L" + MC + "core/BlockPos;L" + MC + "world/level/block/Block;II)V", "void"));
        r.add(new Rule("block-updates", MC + "world/level/Level", "tickBlockEntities", "()V", "void"));
        for (String owner : List.of(level, MC + "world/level/Level")) {
            r.add(new Rule("block-updates", owner, "updateNeighborsAt", "(L" + MC + "core/BlockPos;L" + MC + "world/level/block/Block;L" + MC + "world/level/redstone/Orientation;)V", "void"));
            r.add(new Rule("block-updates", owner, "updateNeighborsAtExceptFromFacing", "(L" + MC + "core/BlockPos;L" + MC + "world/level/block/Block;L" + MC + "core/Direction;L" + MC + "world/level/redstone/Orientation;)V", "void"));
            r.add(new Rule("block-updates", owner, "neighborChanged", "(L" + MC + "core/BlockPos;L" + MC + "world/level/block/Block;L" + MC + "world/level/redstone/Orientation;)V", "void"));
            r.add(new Rule("block-updates", owner, "neighborChanged", "(L" + MC + "world/level/block/state/BlockState;L" + MC + "core/BlockPos;L" + MC + "world/level/block/Block;L" + MC + "world/level/redstone/Orientation;Z)V", "void"));
        }
        for (String name : List.of("updateNeighbourShapes", "updateIndirectNeighbourShapes")) {
            r.add(new Rule("block-updates", MC + "world/level/block/state/BlockBehaviour$BlockStateBase", name, "(L" + MC + "world/level/LevelAccessor;L" + MC + "core/BlockPos;II)V", "void"));
        }
        return List.copyOf(r);
    }

    private static void replaceBody(MethodNode method, String body) {
        method.instructions.clear();
        method.tryCatchBlocks.clear();
        if (method.localVariables != null) method.localVariables.clear();
        method.visibleLocalVariableAnnotations = null;
        method.invisibleLocalVariableAnnotations = null;

        switch (body) {
            case "fullSkylight" -> {
                // The constructor retains section selection and ordering, including both
                // boundary sections. Never consult stored light or schedule propagation.
                Label blockLight = new Label();
                method.visitVarInsn(Opcodes.ALOAD, 3);
                method.visitFieldInsn(Opcodes.GETSTATIC, MC + "world/level/LightLayer", "SKY", "L" + MC + "world/level/LightLayer;");
                method.visitJumpInsn(Opcodes.IF_ACMPNE, blockLight);
                method.visitVarInsn(Opcodes.ALOAD, 5);
                method.visitVarInsn(Opcodes.ILOAD, 4);
                method.visitMethodInsn(Opcodes.INVOKEVIRTUAL, "java/util/BitSet", "set", "(I)V", false);
                method.visitVarInsn(Opcodes.ALOAD, 7);
                method.visitTypeInsn(Opcodes.NEW, MC + "world/level/chunk/DataLayer");
                method.visitInsn(Opcodes.DUP);
                method.visitIntInsn(Opcodes.BIPUSH, 15);
                method.visitMethodInsn(Opcodes.INVOKESPECIAL, MC + "world/level/chunk/DataLayer", "<init>", "(I)V", false);
                method.visitMethodInsn(Opcodes.INVOKEVIRTUAL, MC + "world/level/chunk/DataLayer", "getData", "()[B", false);
                method.visitMethodInsn(Opcodes.INVOKEINTERFACE, "java/util/List", "add", "(Ljava/lang/Object;)Z", true);
                method.visitInsn(Opcodes.POP);
                method.visitInsn(Opcodes.RETURN);
                method.visitLabel(blockLight);
                method.visitFrame(Opcodes.F_SAME, 0, null, 0, null);
                // Explicit zero block light also clears stale light from saved chunks.
                method.visitVarInsn(Opcodes.ALOAD, 6);
                method.visitVarInsn(Opcodes.ILOAD, 4);
                method.visitMethodInsn(Opcodes.INVOKEVIRTUAL, "java/util/BitSet", "set", "(I)V", false);
                method.visitInsn(Opcodes.RETURN);
            }
            case "recipes" -> {
                method.visitMethodInsn(Opcodes.INVOKESTATIC, "java/util/List", "of", "()Ljava/util/List;", true);
                method.visitMethodInsn(Opcodes.INVOKESTATIC, MC + "world/item/crafting/RecipeMap", "create", "(Ljava/lang/Iterable;)L" + MC + "world/item/crafting/RecipeMap;", false);
                method.visitInsn(Opcodes.ARETURN);
            }
            case "advancements" -> {
                method.visitMethodInsn(Opcodes.INVOKESTATIC, "java/util/Map", "of", "()Ljava/util/Map;", true);
                method.visitInsn(Opcodes.ARETURN);
            }
            case "future" -> {
                method.visitInsn(Opcodes.ACONST_NULL);
                method.visitMethodInsn(Opcodes.INVOKESTATIC, "java/util/concurrent/CompletableFuture", "completedFuture", "(Ljava/lang/Object;)Ljava/util/concurrent/CompletableFuture;", false);
                method.visitInsn(Opcodes.ARETURN);
            }
            case "barrier" -> {
                method.visitVarInsn(Opcodes.ALOAD, 1);
                method.visitInsn(Opcodes.ACONST_NULL);
                method.visitMethodInsn(Opcodes.INVOKEINTERFACE, MC + "server/packs/resources/PreparableReloadListener$PreparationBarrier", "wait", "(Ljava/lang/Object;)Ljava/util/concurrent/CompletableFuture;", true);
                method.visitInsn(Opcodes.ARETURN);
            }
            case "void" -> method.visitInsn(Opcodes.RETURN);
            case "false" -> {
                method.visitInsn(Opcodes.ICONST_0);
                method.visitInsn(Opcodes.IRETURN);
            }
            case "zeroFloat" -> {
                method.visitInsn(Opcodes.FCONST_0);
                method.visitInsn(Opcodes.FRETURN);
            }
            case "null" -> {
                method.visitInsn(Opcodes.ACONST_NULL);
                method.visitInsn(Opcodes.ARETURN);
            }
            case "lazyFixer" -> {
                method.visitLdcInsn(Type.getObjectType(MC + "util/datafix/DataFixers"));
                method.visitMethodInsn(Opcodes.INVOKESTATIC, BRIDGE, "lazyFixer", "(Ljava/lang/Class;)Ljava/lang/Object;", false);
                method.visitTypeInsn(Opcodes.CHECKCAST, "com/mojang/datafixers/DataFixer");
                method.visitInsn(Opcodes.ARETURN);
            }
            default -> throw new IllegalArgumentException(body);
        }

        method.visitMaxs(3, Type.getArgumentsAndReturnSizes(method.desc) >> 2);
    }

    @Override
    public byte[] transform(ClassLoader loader, String name, Class<?> redefined, ProtectionDomain domain, byte[] bytes) {
        List<Rule> rules = targets.get(name);
        if (rules == null) return null;
        try {
            String actual = HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(bytes));
            if (!actual.equals(fingerprints.getProperty(name))) {
                throw new IllegalStateException("Unsupported class bytes for " + name + " (SHA-256=" + actual + ")");
            }

            return rewrite(bytes, rules);
        } catch (Throwable failure) {
            System.err.println("[MLP Agent] REFUSED transformation: " + failure);
            return new byte[]{0};
        }
    }

    private byte[] rewrite(byte[] bytes, List<Rule> rules) {
        ClassNode node = new ClassNode(Opcodes.ASM9);
        new ClassReader(bytes).accept(node, ClassReader.EXPAND_FRAMES);
        StaticWorldPatches.apply(node, enabled);
        if (enabled.contains("player-move-events")) MovementEventPatches.apply(node);

        for (Rule rule : rules) {
            MethodNode method = node.methods.stream().filter(m -> m.name.equals(rule.name)
                && m.desc.equals(rule.descriptor)).findFirst().orElse(null);

            if (rule.body.equals("advancements")) {
                if (method != null) throw new IllegalStateException("Unexpected advancement prepare override");
                method = new MethodNode(Opcodes.ACC_PROTECTED, rule.name, rule.descriptor, null, null);
                node.methods.add(method);
            }

            if (method == null) throw new IllegalStateException("Missing target " + rule);

            if (!rule.body.equals("custom")) replaceBody(method, rule.body);
        }

        ClassWriter writer = new ClassWriter(ClassWriter.COMPUTE_MAXS);
        node.accept(writer);

        return writer.toByteArray();
    }

    private record Rule(String feature, String owner, String name, String descriptor, String body) {}
}
