package com.tenbitmelon.machinelearningplayer.debugger;

import org.slf4j.event.Level;

import java.util.Arrays;
import java.util.HashMap;

public class Logger {

    public final HashMap<Level, Boolean> enabledLevels = new HashMap<>();

    public Logger() {
        enabledLevels.put(Level.TRACE, false);
        enabledLevels.put(Level.DEBUG, false);
        enabledLevels.put(Level.INFO, true);
        enabledLevels.put(Level.WARN, true);
        enabledLevels.put(Level.ERROR, true);
    }

    private static String format(String template, Object... args) {
        for (Object arg : args) {
            String value = "";
            if (arg == null) {
                value = "null";
            } else if (arg.getClass().isArray()) {
                value = Arrays.deepToString(new Object[]{arg});
                value = value.substring(1, value.length() - 1);
            } else {
                value = arg.toString();
            }

            template = template.replaceFirst("\\{}", java.util.regex.Matcher.quoteReplacement(value));
        }
        return template;
    }

    private void log(Level level, String message, Object... args) {
        if (isEnabled(level)) {
            System.out.printf("[%s] %s%n", level.name(), format(message, args));
        }
    }

    public void debug(String message, Object... args) {
        log(Level.DEBUG, message, args);
    }

    public void info(String message, Object... args) {
        log(Level.INFO, message, args);
    }

    public void warn(String message, Object... args) {
        log(Level.WARN, message, args);
    }

    public void error(String message, Object... args) {
        log(Level.ERROR, message, args);
    }


    public void trace(String message, Object... args) {
        log(Level.TRACE, message, args);
    }

    public boolean isEnabled(Level level) {
        if (!Debugger.isEnabled() && (level == Level.DEBUG || level == Level.TRACE)) return false;
        return enabledLevels.getOrDefault(level, false);
    }

    public void setEnabled(Level level, boolean enabled) {
        enabledLevels.put(level, enabled);
    }

}
