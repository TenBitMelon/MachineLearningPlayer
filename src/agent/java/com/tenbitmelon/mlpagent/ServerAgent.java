package com.tenbitmelon.mlpagent;

import java.lang.instrument.Instrumentation;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Set;
import java.util.TreeSet;
import java.util.jar.JarFile;

public final class ServerAgent {
    private static JarFile bootstrapJar;

    private ServerAgent() {}

    public static void premain(String options, Instrumentation instrumentation) throws Exception {
        String selected = options != null && !options.isBlank() ? options
            : System.getProperty("mlp.agent.features", System.getenv().getOrDefault("MLP_AGENT_FEATURES", ""));
        Set<String> features = parseFeatures(selected);

        if (features.isEmpty()) return;

        if (features.contains("lazy-datafixer") || features.contains("player-move-events"))
            installBootstrapBridge(instrumentation);
        instrumentation.addTransformer(new OptimizerTransformer(features));

        System.err.println("[MLP Agent] enabled=" + features);
    }

    private static void installBootstrapBridge(Instrumentation instrumentation) throws Exception {
        Path bridge = Files.createTempFile("mlp-agent-bootstrap-", ".jar");

        try (var input = ServerAgent.class.getResourceAsStream("/bootstrap/mlp-agent-bootstrap.bin")) {
            if (input == null) throw new IllegalStateException("Missing embedded bootstrap bridge");

            Files.copy(input, bridge, java.nio.file.StandardCopyOption.REPLACE_EXISTING);
        }

        bridge.toFile().deleteOnExit();
        bootstrapJar = new JarFile(bridge.toFile());
        instrumentation.appendToBootstrapClassLoaderSearch(bootstrapJar);
    }

    private static Set<String> parseFeatures(String options) {
        Set<String> features = new TreeSet<>();
        if (options != null && !options.isBlank()) features.addAll(Arrays.asList(options.split(",", -1)));

        if (!OptimizerTransformer.FEATURES.containsAll(features)) {
            throw new IllegalArgumentException("Unknown features " + features + "; available=" + OptimizerTransformer.FEATURES);
        }

        return Set.copyOf(features);
    }
}
