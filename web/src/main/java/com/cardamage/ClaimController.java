package com.cardamage;

import java.io.IOException;
import java.util.Base64;
import java.util.UUID;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Controller;
import org.springframework.ui.Model;
import org.springframework.web.bind.annotation.ExceptionHandler;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.client.HttpClientErrorException;
import org.springframework.web.client.RestClientException;
import org.springframework.web.client.RestTemplate;
import org.springframework.web.multipart.MaxUploadSizeExceededException;
import org.springframework.web.multipart.MultipartFile;

@Controller
public class ClaimController {

	private static final Logger LOG = LoggerFactory.getLogger(ClaimController.class);

	private final RestTemplate restTemplate;
	private final String predictionUrl;

	public ClaimController(RestTemplate restTemplate, @Value("${prediction.url}") String predictionUrl) {
		this.restTemplate = restTemplate;
		this.predictionUrl = predictionUrl;
	}

	@GetMapping("/")
	public String index() {
		return "redirect:/claims/";
	}

	@GetMapping("/claims/")
	public String form() {
		return "claims";
	}

	@PostMapping("/claims/")
	public String assess(@RequestParam("file") MultipartFile file, Model model) throws IOException {
		String image = Base64.getEncoder().encodeToString(file.getBytes());
		try {
			Claim claim = new Claim(UUID.randomUUID().toString(), image);
			model.addAttribute("result", restTemplate.postForObject(predictionUrl, claim, Assessment.class));
			model.addAttribute("photo", "data:image/*;base64," + image);
		} catch (HttpClientErrorException e) {
			model.addAttribute("error", "This file is not a readable image.");
		} catch (RestClientException e) {
			LOG.error("The prediction server did not answer", e);
			model.addAttribute("error", "The prediction server is not available. Try again in a moment.");
		}
		return "claims";
	}

	@ExceptionHandler(MaxUploadSizeExceededException.class)
	public String tooLarge(Model model) {
		model.addAttribute("error", "This image is larger than 10 MB.");
		return "claims";
	}
}
