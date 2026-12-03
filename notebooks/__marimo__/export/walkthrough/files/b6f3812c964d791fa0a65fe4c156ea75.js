
    function render({ model, el }) {
      // Add main container class
      el.classList.add('optim-widget');

      // Chart container
      const chartContainer = document.createElement('div');
      chartContainer.classList.add('optim-chart');

      // Info display container
      const infoContainer = document.createElement('div');
      infoContainer.classList.add('optim-info-container');

      // Step info
      const stepDiv = document.createElement('div');
      stepDiv.classList.add('optim-row');

      const stepLabel = document.createElement('span');
      stepLabel.classList.add('optim-label');
      stepLabel.textContent = 'Step: ';

      const stepValue = document.createElement('span');
      stepValue.classList.add('optim-value');

      stepDiv.appendChild(stepLabel);
      stepDiv.appendChild(stepValue);

      // Energy info
      const energyDiv = document.createElement('div');
      energyDiv.classList.add('optim-row');

      const energyLabel = document.createElement('span');
      energyLabel.classList.add('optim-label');
      energyLabel.textContent = 'Energy: ';

      const energyValue = document.createElement('span');
      energyValue.classList.add('optim-value');

      energyDiv.appendChild(energyLabel);
      energyDiv.appendChild(energyValue);

      // Delta energy info
      const deltaDiv = document.createElement('div');
      deltaDiv.classList.add('optim-row');

      const deltaLabel = document.createElement('span');
      deltaLabel.classList.add('optim-label');
      deltaLabel.textContent = 'Delta: ';

      const deltaValue = document.createElement('span');
      deltaValue.classList.add('optim-delta');

      deltaDiv.appendChild(deltaLabel);
      deltaDiv.appendChild(deltaValue);

      // Perturbation info
      const pertDiv = document.createElement('div');
      pertDiv.classList.add('optim-row');

      const pertLabel = document.createElement('span');
      pertLabel.classList.add('optim-label');
      pertLabel.textContent = 'Perturbation: ';

      const pertValue = document.createElement('span');
      pertValue.classList.add('optim-perturbation');

      pertDiv.appendChild(pertLabel);
      pertDiv.appendChild(pertValue);

      // Assemble info container
      infoContainer.appendChild(stepDiv);
      infoContainer.appendChild(energyDiv);
      infoContainer.appendChild(deltaDiv);
      infoContainer.appendChild(pertDiv);

      // Buttons container
      const buttonContainer = document.createElement('div');
      buttonContainer.classList.add('optim-button-container');

      // Next button
      const nextButton = document.createElement('button');
      nextButton.textContent = 'Next';
      nextButton.classList.add('optim-btn', 'optim-btn-next');

      buttonContainer.appendChild(nextButton);

      // Controls row: info on the left, button on the right
      const controlsRow = document.createElement('div');
      controlsRow.classList.add('optim-controls');
      controlsRow.appendChild(infoContainer);
      controlsRow.appendChild(buttonContainer);

      // Assemble widget
      el.appendChild(chartContainer);
      el.appendChild(controlsRow);

      // Update function - use direct references to elements
      function updateDisplay() {
        const currentStep = model.get('current_step');
        const energy = model.get('current_energy');
        const delta = model.get('current_delta');
        const perturbation = model.get('current_perturbation');
        const historyLength = model.get('history_length');
        const chartHtml = model.get('chart_html');

        // Update chart
        chartContainer.innerHTML = chartHtml || '';

        stepValue.textContent = `${currentStep} / ${historyLength}`;
        energyValue.textContent = energy.toFixed(4);

        if (delta === null) {
          deltaValue.textContent = '-';
          deltaValue.classList.remove('positive', 'negative', 'zero');
        } else {
          const sign = delta > 0 ? '+' : '';
          deltaValue.textContent = `${sign}${delta.toFixed(4)}`;
          deltaValue.classList.remove('positive', 'negative', 'zero');
          if (delta > 0) {
            deltaValue.classList.add('positive');
          } else if (delta < 0) {
            deltaValue.classList.add('negative');
          } else {
            deltaValue.classList.add('zero');
          }
        }

        pertValue.textContent = perturbation || '-';

        // Update button states
        if (currentStep >= historyLength) {
          nextButton.disabled = true;
        } else {
          nextButton.disabled = false;
        }
      }

      // Event listeners
      nextButton.addEventListener('click', () => {
        model.set('next_triggered', model.get('next_triggered') + 1);
        model.save_changes();
      });

      // Initial update and watch for changes
      updateDisplay();
      model.on('change:current_step', updateDisplay);
      model.on('change:current_energy', updateDisplay);
      model.on('change:current_delta', updateDisplay);
      model.on('change:current_perturbation', updateDisplay);
      model.on('change:history_length', updateDisplay);
      model.on('change:chart_html', updateDisplay);
    }
    export default { render };
    