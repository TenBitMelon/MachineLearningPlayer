package com.tenbitmelon.mlpagent.runtime;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

public final class Hooks {
    // NMS cannot resolve classes defined by a plugin's child class loader.
    private static final ClassValue<Boolean> AGENT_TYPES = new ClassValue<>() {
        @Override
        protected Boolean computeValue(Class<?> type) {
            for (Class<?> current = type; current != null; current = current.getSuperclass()) {
                if (current.getName().equals("com.tenbitmelon.machinelearningplayer.agent.Agent")) return true;
            }
            return false;
        }
    };
    private static final Map<Class<?>, Object> LAZY_FIXERS = new ConcurrentHashMap<>();

    private Hooks() {}

    public static boolean isAgent(Object player) {
        return player != null && AGENT_TYPES.get(player.getClass());
    }

    public static Object fixerField(Class<?> owner, String name) throws ReflectiveOperationException {
        synchronized (owner) {
            var fileFixer = owner.getDeclaredField("FILE_FIXER");
            fileFixer.setAccessible(true);
            if (fileFixer.get(null) == null) {
                var factory = owner.getDeclaredMethod("mlp$initializeFixers");
                factory.setAccessible(true);
                factory.invoke(null);
            }
            var field = owner.getDeclaredField(name);
            field.setAccessible(true);
            return field.get(null);
        }
    }

    public static Object lazyFixer(Class<?> owner) {
        return LAZY_FIXERS.computeIfAbsent(owner, type -> {
            try {
                Class<?> api = Class.forName("com.mojang.datafixers.DataFixer", false, type.getClassLoader());
                return java.lang.reflect.Proxy.newProxyInstance(type.getClassLoader(), new Class<?>[]{api},
                    new java.lang.reflect.InvocationHandler() {
                        private Object real;

                        private synchronized Object real() throws ReflectiveOperationException {
                            if (real == null) {
                                Object result = fixerField(type, "DATA_FIXER");
                                real = result.getClass().getMethod("fixer").invoke(result);
                            }

                            return real;
                        }

                        @Override
                        public Object invoke(Object proxy, java.lang.reflect.Method method, Object[] arguments) throws Throwable {
                            if (method.getDeclaringClass() == Object.class) {
                                return switch (method.getName()) {
                                    case "toString" -> "MLP lazy DataFixer";
                                    case "hashCode" -> System.identityHashCode(proxy);
                                    case "equals" -> proxy == arguments[0];
                                    default -> throw new UnsupportedOperationException(method.toString());
                                };
                            }

                            if (method.getName().equals("update") && (int) arguments[2] >= (int) arguments[3]) {
                                return arguments[1];
                            }

                            try {
                                return method.invoke(real(), arguments);
                            } catch (java.lang.reflect.InvocationTargetException e) {
                                throw e.getCause();
                            }
                        }
                    });
            } catch (Exception failure) {
                throw new IllegalStateException("Cannot create lazy DataFixer", failure);
            }
        });
    }
}
