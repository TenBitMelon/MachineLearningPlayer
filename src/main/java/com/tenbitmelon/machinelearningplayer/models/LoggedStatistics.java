package com.tenbitmelon.machinelearningplayer.models;

import java.util.Map;

public final class LoggedStatistics {
    private float bowSelectedSteps;
    private float bowDrawingSteps;
    private float bowFullyDrawnSteps;
    private float shieldUsingSteps;
    private float damageDealt;
    private float damageTaken;
    private float damageBlocked;
    private float arrowsFired;
    private float arrowsHit;
    private Float hpDiffOnTerminate = null;
    private int numHpDiffs = 0;
    private Float distanceBetween = null;
    private int numDistances = 0;
    private int shots;
    private int hits;
    private int swordHits;
    private int switches;
    private double shotDistance;
    private double shotForce;
    private double hitDistance;
    private double hitForce;
    private double swordDistance;
    private float swordDamage;
    private float bowDamage;
    private int aimSamples;
    private double aimErrorDegrees;
    private double aimReward;
    private int releaseAimSamples;
    private double releaseAimErrorDegrees;

    private static double angleDegrees(double cosine) {
        return Math.toDegrees(Math.acos(Math.clamp(cosine, -1.0, 1.0)));
    }

    public void add(LoggedStatistics stats) {
        shots += stats.shots;
        hits += stats.hits;
        swordHits += stats.swordHits;
        switches += stats.switches;
        shotDistance += stats.shotDistance;
        shotForce += stats.shotForce;
        hitDistance += stats.hitDistance;
        hitForce += stats.hitForce;
        swordDistance += stats.swordDistance;
        swordDamage += stats.swordDamage;
        bowDamage += stats.bowDamage;
        aimSamples += stats.aimSamples;
        aimErrorDegrees += stats.aimErrorDegrees;
        aimReward += stats.aimReward;
        releaseAimSamples += stats.releaseAimSamples;
        releaseAimErrorDegrees += stats.releaseAimErrorDegrees;
        bowSelectedSteps += stats.bowSelectedSteps;
        bowDrawingSteps += stats.bowDrawingSteps;
        bowFullyDrawnSteps += stats.bowFullyDrawnSteps;
        shieldUsingSteps += stats.shieldUsingSteps;
        damageDealt += stats.damageDealt;
        damageTaken += stats.damageTaken;
        damageBlocked += stats.damageBlocked;
        arrowsFired += stats.arrowsFired;
        arrowsHit += stats.arrowsHit;
        if (stats.hpDiffOnTerminate != null) addHpDiffOnTerminate(stats.hpDiffOnTerminate, stats.numHpDiffs);
        if (stats.distanceBetween != null) addDistanceBetween(stats.distanceBetween, stats.numDistances);
    }

    public void addBowSelectedSteps(boolean bool) {
        bowSelectedSteps += bool ? 1 : 0;
    }

    public void addBowDrawingSteps(boolean bool) {
        bowDrawingSteps += bool ? 1 : 0;
    }

    public void addBowFullyDrawnSteps(boolean bool) {
        bowFullyDrawnSteps += bool ? 1 : 0;
    }

    public void addShieldUsingSteps(boolean bool) {
        shieldUsingSteps += bool ? 1 : 0;
    }

    public void addDamageDealt(float number) {
        damageDealt += number;
    }

    public void addDamageTaken(float number) {
        damageTaken += number;
    }

    public void addDamageBlocked(float number) {
        damageBlocked += number;
    }

    public void addArrowsFired(boolean bool) {
        arrowsFired += (bool ? 1 : 0);
    }

    public void addArrowsHit(float number) {
        arrowsHit += number;
    }

    public void addArrowsHit(boolean bool) {
        addArrowsHit(bool ? 1 : 0);
    }

    public void addHpDiffOnTerminate(float number) {
        addHpDiffOnTerminate(number, 1);
    }

    public void addHpDiffOnTerminate(float number, int nums) {
        if (hpDiffOnTerminate == null) hpDiffOnTerminate = 0f;
        hpDiffOnTerminate += number;
        numHpDiffs += nums;
    }

    public void addDistanceBetween(float number) {
        addDistanceBetween(number, 1);
    }

    public void addDistanceBetween(float number, int nums) {
        if (distanceBetween == null) distanceBetween = 0f;
        distanceBetween += number;
        numDistances += nums;
    }

    public void shot(float distance, float force) {
        shots++;
        shotDistance += distance;
        shotForce += force;
    }

    public void arrowHit(float releaseDistance, float force) {
        hits++;
        hitDistance += releaseDistance;
        hitForce += force;
    }

    public void swordHit(float distance, float damage) {
        swordHits++;
        swordDistance += distance;
        swordDamage += damage;
    }

    public void bowDamage(float damage) {bowDamage += damage;}

    public void switchedSlot() {switches++;}

    public void aim(double cosine, float reward) {
        aimSamples++;
        aimErrorDegrees += angleDegrees(cosine);
        aimReward += reward;
    }

    public void releaseAim(double cosine) {
        releaseAimSamples++;
        releaseAimErrorDegrees += angleDegrees(cosine);
    }

    public float bowSelectedSteps() {return bowSelectedSteps;}

    public float bowDrawingSteps() {return bowDrawingSteps;}

    public float bowFullyDrawnSteps() {return bowFullyDrawnSteps;}

    public float shieldUsingSteps() {return shieldUsingSteps;}

    public float damageDealt() {return damageDealt;}

    public float damageTaken() {return damageTaken;}

    public float damageBlocked() {return damageBlocked;}

    public float arrowsFired() {return arrowsFired;}

    public float arrowsHit() {return arrowsHit;}

    public Float avgHpDiffOnTerminate() {return hpDiffOnTerminate == null ? null : hpDiffOnTerminate / numHpDiffs;}

    public Float avgDistanceBetween() {return distanceBetween == null ? null : distanceBetween / numDistances;}

    public float swordDamage() {return swordDamage;}

    public float bowDamage() {return bowDamage;}

    public void logWeapons(Map<String, Object> row) {
        row.put("avg_aim_error_deg", aimSamples == 0 ? null : aimErrorDegrees / aimSamples);
        row.put("avg_arrow_release_aim_error_deg", releaseAimSamples == 0 ? null : releaseAimErrorDegrees / releaseAimSamples);
        row.put("aim_reward", aimReward);
        row.put("slot_switches", switches);
        row.put("sword_hits", swordHits);
        row.put("sword_damage_dealt", swordDamage);
        row.put("bow_damage_dealt", bowDamage);
        row.put("avg_sword_hit_distance", swordHits == 0 ? null : swordDistance / swordHits);
        row.put("avg_arrow_release_distance", shots == 0 ? null : shotDistance / shots);
        row.put("avg_arrow_draw_force", shots == 0 ? null : shotForce / shots);
        row.put("avg_arrow_hit_release_distance", hits == 0 ? null : hitDistance / hits);
        row.put("avg_arrow_hit_draw_force", hits == 0 ? null : hitForce / hits);
    }
}
