package com.tenbitmelon.machinelearningplayer;

import org.yaml.snakeyaml.LoaderOptions;
import org.yaml.snakeyaml.Yaml;
import org.yaml.snakeyaml.constructor.Constructor;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

public final class EvaluationConfig {
    public List<Match> matches;

    public static EvaluationConfig fromFile(Path file) throws IOException {
        LoaderOptions options = new LoaderOptions();
        options.setAllowDuplicateKeys(false);

        EvaluationConfig config = new Yaml(new Constructor(EvaluationConfig.class, options)).load(Files.readString(file));

        if (config == null || config.matches == null || config.matches.isEmpty())
            throw new IllegalArgumentException("An evaluation requires at least one match");

        for (Match match : config.matches) {
            if (match == null || match.episodes < 1)
                throw new IllegalArgumentException("Each match requires a positive episode count");

            validate(match.first);
            validate(match.second);
        }

        return config;
    }

    private static void validate(Competitor model) {
        if (model == null || model.experimentId == null || model.experimentId.isBlank() || model.checkpoint < 0)
            throw new IllegalArgumentException("Each competitor requires an experiment ID and checkpoint");
    }

    public static final class Match {
        public Competitor first;
        public Competitor second;
        public int episodes;
    }

    public static final class Competitor {
        public String experimentId;
        public int checkpoint = -1;

        public String alias() {
            return experimentId + "@" + checkpoint;
        }
    }
}
