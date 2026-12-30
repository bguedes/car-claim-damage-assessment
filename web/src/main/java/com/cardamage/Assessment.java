package com.cardamage;

import java.util.Map;

/** Answer of the prediction server. A field is null when its question was not asked. */
public record Assessment(boolean carDetected, String seenAs, Boolean isDamaged, String localization,
		String severity, Map<String, Double> confidence) {

	/** Confidence as shown on the page, for example "87 %". */
	public String percent(String field) {
		Double value = confidence == null ? null : confidence.get(field);
		return value == null ? "" : Math.round(value * 100) + " %";
	}
}
