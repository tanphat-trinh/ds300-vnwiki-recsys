/* Reusable multiple-choice quiz widget.
 * Markup: .quiz[data-explanation] > .quiz-q, .quiz-options > button.quiz-option[data-correct]
 * Optional progress element: [data-quiz-progress]
 */
(function () {
  "use strict";

  var quizzes = Array.prototype.slice.call(document.querySelectorAll("[data-quiz]"));
  var progress = document.querySelector("[data-quiz-progress]");
  var solved = 0;

  function updateProgress() {
    if (!progress) return;
    progress.textContent = "Đã trả lời đúng " + solved + "/" + quizzes.length + " câu.";
  }

  quizzes.forEach(function (quiz) {
    var options = Array.prototype.slice.call(quiz.querySelectorAll(".quiz-option"));
    var feedback = quiz.querySelector(".quiz-feedback");
    var explanation = quiz.getAttribute("data-explanation") || "";
    var done = false;

    options.forEach(function (option) {
      option.addEventListener("click", function () {
        if (done) return;
        var correct = option.getAttribute("data-correct") === "true";
        if (correct) {
          done = true;
          solved += 1;
          option.classList.add("correct");
          options.forEach(function (other) {
            other.disabled = true;
            other.classList.remove("wrong");
          });
          if (feedback) {
            feedback.className = "quiz-feedback ok";
            feedback.textContent = "Đúng. " + explanation;
          }
          updateProgress();
        } else {
          option.classList.add("wrong");
          if (feedback) {
            feedback.className = "quiz-feedback try";
            feedback.textContent = "Chưa đúng. Thử lại hoặc xem lại công thức ngay phía trên.";
          }
          window.setTimeout(function () {
            option.classList.remove("wrong");
          }, 1400);
        }
      });
    });
  });

  updateProgress();
})();
