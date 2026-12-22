package com.tenbitmelon.mlpagent.runtime;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

public final class Hooks {
    private static final Map<Class<?>, Object> LAZY_FIXERS = new ConcurrentHashMap<>();

    private Hooks() {}

    public static Object lazyFixer(Class<?> owner) {
        return LAZY_FIXERS.computeIfAbsent(owner, type -> {
            try {
                Class<?> api = Class.forName("com.mojang.datafixers.DataFixer", false, type.getClassLoader());
                return java.lang.reflect.Proxy.newProxyInstance(type.getClassLoader(), new Class<?>[]{api},
                    new java.lang.reflect.InvocationHandler() {
                        private Object real;

                        private synchronized Object real() throws ReflectiveOperationException {
                            if (real == null) {
                                var factory = type.getDeclaredMethod("createFixerUpper");
                                factory.setAccessible(true);
                                Object result = factory.invoke(null);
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
