document.querySelector("form").addEventListener("submit",function(){

    let review=document.querySelector("textarea").value;

    if(review.trim()==""){

        alert("Please enter a review.");

        event.preventDefault();

    }

});