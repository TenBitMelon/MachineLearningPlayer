plugins {
    `java-library`
    id("io.papermc.paperweight.userdev") version "2.0.0-beta.17"
    id("xyz.jpenilla.run-paper") version "2.3.1"

//    id("org.bytedeco.gradle-javacpp-platform") version "1.5.12"
    id("org.bytedeco.gradle-javacpp-platform") version "1.5.10"

    id("com.gradleup.shadow") version "8.3.6"
}

group = "com.tenbitmelon.machinelearningplayer"
version = "1.0.0-SNAPSHOT"

java {
    toolchain.languageVersion = JavaLanguageVersion.of(21)
}

ext.set("javacppPlatform", "windows-x86_64")

repositories {
    mavenCentral()
    maven("https://repo.papermc.io/repository/maven-public/") {
        name = "papermc"
    }
    // Resolve archived native presets only from libs, never remote snapshot metadata.
    exclusiveContent {
        forRepository {
            flatDir {
                name = "localBytedeco"
                dirs("libs")
            }
        }
        filter {
            includeModule("org.bytedeco", "pytorch")
            includeModule("org.bytedeco", "cuda")
            includeModule("org.bytedeco", "openblas")
            includeModule("org.bytedeco", "mkl")
        }
    }
}

dependencies {
    paperweight.paperDevBundle("1.21.5-R0.1-SNAPSHOT")

    // LeakLogger uses NativeAllocationTracer, which requires the newer JavaCPP runtime.
    implementation("org.bytedeco:javacpp:1.5.13")
    implementation("org.bytedeco:javacpp:1.5.13:windows-x86_64")

    // Flat-directory artifacts have no transitive metadata, so list their Java and native JARs.
    implementation("org.bytedeco:pytorch:2.7.1-1.5.12-20250613.193524-13")
    implementation("org.bytedeco:pytorch:2.7.1-1.5.12-20250613.193524-13:windows-x86_64-gpu")
    implementation("org.bytedeco:cuda:12.9-9.10-1.5.12-20250612.145546-3")
    implementation("org.bytedeco:cuda:12.9-9.10-1.5.12-20250612.145546-3:windows-x86_64")

    implementation("org.bytedeco:openblas:0.3.29-1.5.12-20250601.130149-30")
    implementation("org.bytedeco:openblas:0.3.29-1.5.12-20250601.130149-30:windows-x86_64")

    implementation("org.bytedeco:mkl:2025.2-1.5.12:windows-x86_64")

    testImplementation(platform("org.junit:junit-bom:5.10.2"))
    testImplementation("org.junit.jupiter:junit-jupiter")
    testRuntimeOnly("org.junit.platform:junit-platform-launcher")
}

tasks {
    compileJava {
        options.release = 21
    }
    javadoc {
        options.encoding = Charsets.UTF_8.name()
    }
    test {
        useJUnitPlatform()
        testLogging {
            events("passed", "skipped", "failed")
            showStandardStreams = true
        }
    }

    jar {
        manifest {
            attributes(
                "Class-Path" to configurations.runtimeClasspath.get().joinToString(" ") { "lib/${it.name}" },
            )
        }
    }

    shadowJar {
        archiveClassifier.set("")
        mergeServiceFiles()

        dependencies {
            exclude(dependency("org.bytedeco:.*"))
        }
    }
}

tasks.register<Copy>("copyDependencies") {
    from(configurations.runtimeClasspath) {
//        include("*.jar")
        include("**/*.jar")
    }
    into("C:\\Users\\Aidan\\Desktop\\Minecraft Servers\\Paper Server (Machine Learning Player)\\plugins\\lib\\")
}

tasks.register<Copy>("copyJarToServer") {
    dependsOn(tasks.shadowJar, "copyDependencies")
    from(tasks.shadowJar.get().archiveFile)
    into("C:\\Users\\Aidan\\Desktop\\Minecraft Servers\\Paper Server (Machine Learning Player)\\plugins\\")
}
