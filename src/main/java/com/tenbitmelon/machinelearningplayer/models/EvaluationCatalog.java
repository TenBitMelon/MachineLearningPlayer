package com.tenbitmelon.machinelearningplayer.models;

import com.tenbitmelon.machinelearningplayer.ExperimentConfig;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.attribute.FileTime;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.function.Consumer;

public final class EvaluationCatalog {
    private final Path root;

    public EvaluationCatalog(Path root) {
        this.root = root.toAbsolutePath().normalize();
    }

    public Path experiment(String id) {
        Path path = root.resolve(id).normalize();
        if (!root.equals(path.getParent()) || !path.getFileName().toString().equals(id))
            throw new IllegalArgumentException("Invalid experiment ID: " + id);
        return path;
    }

    public List<String> experiments() throws IOException {
        if (!Files.isDirectory(root)) return List.of();
        try (var paths = Files.list(root)) {
            return paths.filter(p -> Files.isRegularFile(p.resolve("args.yaml")))
                .map(p -> p.getFileName().toString()).sorted().toList();
        }
    }

    public List<String> newestExperiments(int limit) throws IOException {
        record Run(String id, FileTime saved) {}
        var runs = new ArrayList<Run>();

        for (String id : experiments()) {
            runs.add(new Run(id, Files.getLastModifiedTime(experiment(id).resolve("args.yaml"))));
        }

        return runs.stream()
            .sorted(Comparator.comparing(Run::saved).reversed())
            .limit(limit)
            .map(Run::id)
            .toList();
    }

    public List<Integer> checkpoints(String id) throws IOException {
        Path run = experiment(id);
        if (!Files.isRegularFile(run.resolve("args.yaml"))) return List.of();

        Path directory = run.resolve("model_files");
        if (!Files.isDirectory(directory)) return List.of();

        try (var paths = Files.list(directory)) {
            return paths.filter(Files::isRegularFile).map(p -> p.getFileName().toString())
                .filter(n -> n.matches("[0-9]+\\.pt"))
                .map(n -> n.substring(0, n.length() - 3))
                .filter(n -> {
                    try {
                        Integer.parseInt(n);
                        return true;
                    } catch (NumberFormatException e) {
                        return false;
                    }
                })
                .map(Integer::parseInt).sorted().toList();
        }
    }

    public Path checkpoint(String id, int iteration) {
        Path path = experiment(id).resolve("model_files").resolve(iteration + ".pt");
        if (iteration < 0 || !Files.isRegularFile(path))
            throw new IllegalArgumentException("Checkpoint not found: " + id + "/" + iteration);
        return path;
    }

    public ExperimentConfig config(String id) {
        String file = experiment(id).resolve("args.yaml").toString();
        return ExperimentConfig.fromFile(file);
    }

    public ExperimentConfig config(String id, Consumer<String> warning) {
        String file = experiment(id).resolve("args.yaml").toString();
        return ExperimentConfig.fromFile(file, warning);
    }
}
