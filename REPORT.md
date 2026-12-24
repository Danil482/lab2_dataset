# lab 2. predicting replies in Kairos Outreach

## 1. results

the final model is a single logistic regression with features from the recipient's profile, previous posts and planned messages.

the final within-campaign AUC was 0.8402 on validation and 0.7761 on test. the original baseline gave 0.7377 on validation and 0.7304 on test in my run. the README reports 0.7381 and 0.7304 respectively. the improvement over the reproduced baseline was 0.1025 on validation and 0.0457 on test.

## 2. solution history

the scores in this section are within-campaign AUC on validation. i compared each version with the previous one. when several features changed together, the score is for the whole change.

### first experiments

i first prepared the job title, industry, profile text and the person's own posts. i tried ranking profile features relative to a reference group, separating original posts from reposts and comparing comments with reactions. as the exact date of the first message was unavailable, i also compared the date of the last post with the dates of other recipients' last posts.

the first version with logistic regression used contact details, profile information and posting activity. for posts i kept only activity statistics from before the first message. i ran this version with and without text similarity. without it, AUC was 0.7175.

to check how typical a recipient was for a campaign, i combined the job title and industry with up to 1,200 characters from the headline and summary. i calculated the smoothed mean cosine similarity between this person's TF-IDF vector and the vectors of other training recipients in the same campaign and channel. adding this feature gave 0.7283. the next version used a weight of 1 for email and 0.4 for LinkedIn and gave 0.7290.

### followers and activity

the model already used the log follower count. i kept this feature and added a second copy clipped to the range from 6 to 8. this allowed the model to learn a different slope in the middle of the range. AUC increased from 0.7290 to 0.7654.

two people can have a similar number of followers, while one regularly posts and the other has a detailed profile with very little recent activity. i wanted to check whether this difference mattered.

i compared each person with the training recipients in the same campaign. for activity i averaged the percentile ranks of the number of posts and the mean log reaction count. for experience i did the same with the numbers of positions and skills. the feature was `reach * (activity - experience)`, where reach is the clipped log follower count rescaled to the range from 0 to 1. adding this feature together with the skills rank and Premium status gave 0.7988.

### email and LinkedIn

i kept profile similarity only for email and replaced several frequency features with one. i counted how often other training recipients in the campaign had the same first channel, first step, email type and combination of filled fields (title, country and industry). i also used the channel and these three flags together as a contact pattern. this version gave 0.8065.

removing a redundant step that masked validation labels left AUC unchanged at 0.8065. only training labels were used to fit the model in both runs.

i used the subject and text of all planned steps. the data does not tell us which of these steps were actually sent. a word that occurs in every recipient's planned sequence tells us very little about why a particular person was contacted. i multiplied each word's TF-IDF value by the number of training recipients in the campaign whose planned messages did not contain it. i then calculated cosine similarity between the adjusted message text and the recipient's profile. this increased AUC to 0.8114.

for email, adding the smoothed share of original posts with at least two comments gave 0.8167. i then let the model learn separate effects for LinkedIn invitations and direct messages. i used post counts and seniority and combined audience size with two flags for having any posts and having original posts. this gave 0.8190.

next i added posting frequency and the median interval between original posts. for LinkedIn, i also used technical terms in the profile and TF-IDF features from the title and industry. together these changes gave 0.8240.

the length of the first planned message brought the score to 0.8253. i then checked whether the profile could help when an email recipient had no job title in the contact list. for these recipients i used seniority words from the headline, audience size and engagement. i also compared the attention a person's posts received with how often they posted. these changes gave 0.8329.

### job history and final simplification

the contact list and the LinkedIn profile can give different job titles for the same person. i wanted to see whether this difference was useful for predicting replies. i tried two features separately on the 0.8329 version.

- the first checks whether the title and the LinkedIn headline fall into different groups based on keywords for executives and managers. a third group contains titles where neither was found. both fields have to be filled in. this gave 0.8366.
- the second checks whether the title has more words in common with previous positions than with current ones. i counted each word of at least three characters once. both parts of the work history have to be available. this gave 0.8363.

together they gave 0.8406. i also checked whether it was enough to know that the work history was filled in. adding this flag alone to the 0.8329 model gave 0.8326.

removing the channel weights from the model with both title features gave 0.8402. i kept this simpler version as the difference was only 0.0004.

## 3. other experiments (not lucky)

i counted words related to business, teams and software in the planned messages and combined them with the recipient's job level. on the 0.8329 model, using the first message gave 0.8296 and using the whole plan with the job title from the contact list gave 0.8326.

moving LinkedIn scores 20% closer to the campaign's mean training score improved validation AUC from 0.8329 to 0.8363. i also checked this on train with six repetitions of five-fold cross-validation grouped by person. it helped in three of the six repetitions and the mean gain was only 0.00002.

adding an indicator for available job history and the interaction between job level and message content to the 0.8406 version gave 0.8409. i left these out as the difference was small and the extra word lists made the model more complicated.

## 4. final model

i used `LogisticRegression` with `C=0.05`, `solver="liblinear"`, `max_iter=400`, `tol=1e-5` and `random_state=42`. the model, scaler and category encoder were fitted on train. the decision function gives one score per person and campaign.

- 39 numerical features are standardised using the training mean and standard deviation and clipped to the range from -4 to 4.
- some features have separate coefficients for each channel or campaign. for example, the same number of followers can have a different effect for an email and a LinkedIn invitation.
- TF-IDF uses up to 24,000 terms, `min_df=3` and `sublinear_tf=True`. the vocabulary is fitted on unique training profile texts. for LinkedIn, the TF-IDF values for the job title and industry also go directly into the model.

i kept the feature multipliers from the earlier experiments. setting the multiplier for LinkedIn text to 1 instead of 3 reduced validation AUC from 0.8406 to 0.8386. setting the multipliers for the campaign, contact pattern and their combination to 1 instead of 4, 1.5 and 2 gave 0.8320. both checks used the version with channel weights.

## 5. errors and limitations

the biggest drop from validation to test was on LinkedIn. i grouped comparisons by the channel used for the first contact. when both people were contacted by email, AUC was 0.8442 on validation and 0.7927 on test. when both were contacted on LinkedIn, it fell from 0.7923 to 0.5821. the baseline did better on these test comparisons with 0.6058.

the version before adding job history and removing channel weights gave 0.7755 on test. after these changes, email AUC stayed at 0.7927 and LinkedIn AUC went down from 0.6077 to 0.5821. the improvement came from comparisons between an email recipient and a LinkedIn recipient in the same campaign, where AUC increased from 0.7672 to 0.7910. overall, the gain was only 0.0006.

i would like to have the person's profile at the time of the first message. the profiles were collected in 2026, after most of the messages. a title that matches an earlier job may have been correct when the campaign started. also, someone with more previous jobs has more chances to match a word in the contact list. the two features cannot tell us when a person changed jobs.

there were only 74 replies on test. the 95% interval from `evaluate.py` was 0.6877 to 0.8306. i also sampled campaigns with replacement 10,000 times, using the same campaigns for both models in each run. the 95% interval for the difference from the baseline was +0.0024 to +0.0893. for the difference from the 0.7755 version it was -0.0061 to +0.0100. these intervals do not account for the number of experiments tried.

earlier versions had already been evaluated on the same test set. the gap between validation and test helped me decide what to investigate further, so the final test result is exploratory.

several features use other training recipients from the same campaign. i would also like to check how well the model works when the whole campaign is new.
