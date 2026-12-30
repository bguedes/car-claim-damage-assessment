package com.cardamage;

import static org.hamcrest.Matchers.containsString;
import static org.hamcrest.Matchers.not;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.jsonPath;
import static org.springframework.test.web.client.match.MockRestRequestMatchers.requestTo;
import static org.springframework.test.web.client.response.MockRestResponseCreators.withBadRequest;
import static org.springframework.test.web.client.response.MockRestResponseCreators.withServerError;
import static org.springframework.test.web.client.response.MockRestResponseCreators.withSuccess;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.multipart;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.content;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import org.hamcrest.Matcher;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.AutoConfigureMockMvc;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.http.MediaType;
import org.springframework.mock.web.MockMultipartFile;
import org.springframework.test.web.client.MockRestServiceServer;
import org.springframework.test.web.client.ResponseCreator;
import org.springframework.test.web.servlet.MockMvc;
import org.springframework.web.client.RestTemplate;

@SpringBootTest(properties = "prediction.url=http://prediction/claim")
@AutoConfigureMockMvc
class ClaimControllerTest {

	@Autowired
	MockMvc web;
	@Autowired
	RestTemplate restTemplate;
	MockRestServiceServer prediction;

	@BeforeEach
	void setUp() {
		prediction = MockRestServiceServer.createServer(restTemplate);
	}

	@Test
	void showsTheAssessment() throws Exception {
		submit(json("""
				{"claimId":"1","carDetected":true,"isDamaged":true,"localization":"Front","severity":"Severe",
				"confidence":{"isDamaged":0.99,"localization":0.871,"severity":0.6}}"""),
				containsString("Front"), containsString("87 %"), containsString("Severe"));
	}

	@Test
	void stopsWhenThereIsNoCar() throws Exception {
		submit(json("""
				{"carDetected":false,"seenAs":"Cat","isDamaged":null,"localization":null,"severity":null,
				"confidence":{"seenAs":0.93}}"""),
				containsString("No car found"), containsString("Cat"), containsString("93 %"), not(containsString("Severity")));
	}

	@Test
	void explainsAnUnreadableImage() throws Exception {
		submit(withBadRequest(), containsString("not a readable image"));
	}

	@Test
	void explainsAMissingPredictionServer() throws Exception {
		submit(withServerError(), containsString("not available"));
	}

	private static ResponseCreator json(String body) {
		return withSuccess(body, MediaType.APPLICATION_JSON);
	}

	@SafeVarargs
	private void submit(ResponseCreator answer, Matcher<String>... expected) throws Exception {
		prediction.expect(requestTo("http://prediction/claim"))
				.andExpect(jsonPath("$.carImageBased64encoding").value("AQID"))
				.andRespond(answer);
		var page = web.perform(multipart("/claims/").file(new MockMultipartFile("file", new byte[] { 1, 2, 3 })))
				.andExpect(status().isOk());
		for (Matcher<String> matcher : expected) {
			page.andExpect(content().string(matcher));
		}
		prediction.verify();
	}
}
