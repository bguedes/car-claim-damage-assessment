package com.cardamage;

/** What the web application sends to the prediction server. */
public record Claim(String claimId, String carImageBased64encoding) {
}
